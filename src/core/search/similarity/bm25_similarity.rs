// Copyright 2019 Zhizhesihai (Beijing) Technology Limited.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// See the License for the specific language governing permissions and
// limitations under the License.

//! BM25 Similarity. Introduced in Stephen E. Robertson, Steve Walker,
//! Susan Jones, Micheline Hancock-Beaulieu, and Mike Gatford. Okapi at TREC-3.
//! In Proceedings of the Third *T*ext *RE*trieval *C*onference (TREC 1994).
//! Gaithersburg, USA, November 1994.

use error::Result;
use std::fmt;
use std::sync::Arc;

use core::codec::doc_values::NumericDocValues;
use core::codec::field_infos::FieldInvertState;
use core::codec::Codec;
use core::index::reader::SearchLeafReader;
use core::search::explanation::Explanation;
use core::search::similarity::{SimScorer, SimWeight, Similarity};
use core::search::statistics::{CollectionStatistics, TermStatistics};
use core::util::SmallFloat;
use core::util::{DocId, KeyedContext};

lazy_static! {
    static ref NORM_TABLE: [f64; 256] = {
        let mut norm_table: [f64; 256] = [0f64; 256];
        for (i, norm) in norm_table.iter_mut().enumerate().skip(1) {
            let f = SmallFloat::byte315_to_float(i as u8) as f64;
            *norm = 1f64 / (f * f);
        }
        norm_table[0] = 1f64 / norm_table[255];
        norm_table
    };
}

pub const DEFAULT_BM25_K1: f64 = 1.2;
pub const DEFAULT_BM25_B: f64 = 0.75;

/// BM25 Similarity.
pub struct BM25Similarity {
    k1: f64,
    b: f64,
}

impl Default for BM25Similarity {
    fn default() -> Self {
        BM25Similarity::new(DEFAULT_BM25_K1, DEFAULT_BM25_B)
    }
}

impl BM25Similarity {
    pub fn new(k1: f64, b: f64) -> BM25Similarity {
        BM25Similarity { k1, b }
    }

    fn sloppy_freq(distance: i32) -> f64 {
        1.0 / (distance as f64 + 1.0)
    }

    /// The default implementation computes the average as sumTotalTermFreq / docCount,
    /// or returns 1 if the index does not store sumTotalTermFreq:
    /// any field that omits frequency information).
    fn avg_field_length(collection_stats: &CollectionStatistics) -> f64 {
        let sum_total_term_freq = collection_stats.sum_total_term_freq;
        if sum_total_term_freq <= 0 {
            1f64
        } else {
            let mut doc_count = collection_stats.doc_count;
            if doc_count == -1 {
                doc_count = collection_stats.max_doc;
            };
            (sum_total_term_freq as f64 / doc_count as f64) as f64
        }
    }

    pub fn compute_norm(state: &FieldInvertState) -> i64 {
        let num_terms = state.length - state.num_overlap;
        BM25Similarity::encode_norm_value(state.boost, num_terms) as i64
    }

    pub fn encode_norm_value(boost: f64, field_length: i32) -> u8 {
        SmallFloat::float_to_byte315((boost / (field_length as f64)).sqrt() as f32)
    }

    #[inline]
    fn decode_norm_value(b: usize) -> f64 {
        NORM_TABLE[b] as f64
    }

    fn idf(term_stats: &[TermStatistics], collection_stats: &CollectionStatistics) -> f64 {
        let mut idf = 0.0f64;
        let doc_count = if collection_stats.doc_count == -1 {
            collection_stats.max_doc
        } else {
            collection_stats.doc_count
        };

        for term_stat in term_stats {
            let doc_freq = term_stat.doc_freq;
            idf += (1.0 + (doc_count as f64 - doc_freq as f64 + 0.5) / (doc_freq as f64 + 0.5)).ln()
                as f64;
        }

        idf
    }

    fn idf_explain(
        &self,
        collection_stats: &CollectionStatistics,
        term_stats: &[TermStatistics],
    ) -> Explanation {
        let mut idf_total = 0f64;
        let mut details: Vec<Explanation> = vec![];
        for stat in term_stats {
            let doc_freq = stat.doc_freq;
            let doc_count = if collection_stats.doc_count == -1 {
                collection_stats.max_doc
            } else {
                collection_stats.doc_count
            };

            let idf = (1.0 + (doc_count as f64 - doc_freq as f64 + 0.5) / (doc_freq as f64 + 0.5))
                .ln() as f64;
            idf_total += idf;
            details.push(Explanation::new(
                true,
                idf,
                "idf, computed as log(1 + (docCount - docFreq + 0.5) / (docFreq + 0.5)) from:"
                    .to_string(),
                vec![
                    Explanation::new(true, doc_freq as f64, "docFreq".to_string(), vec![]),
                    Explanation::new(true, doc_count as f64, "docCount".to_string(), vec![]),
                ],
            ))
        }

        Explanation::new(true, idf_total, "idf() sum of:".to_string(), details)
    }
}

impl<C: Codec> Similarity<C> for BM25Similarity {
    fn compute_weight(
        &self,
        collection_stats: &CollectionStatistics,
        term_stats: &[TermStatistics],
        _context: Option<&KeyedContext>,
        boost: f64,
    ) -> Box<dyn SimWeight<C>> {
        let avgdl = BM25Similarity::avg_field_length(&collection_stats);
        let idf = BM25Similarity::idf(&term_stats, &collection_stats);
        let field = collection_stats.field.clone();
        let mut cache: [f64; 256] = [0f64; 256];
        for (i, c) in cache.iter_mut().enumerate() {
            *c = self.k1
                * ((1.0 - self.b) + self.b * (BM25Similarity::decode_norm_value(i) / avgdl));
        }

        Box::new(BM25SimWeight::new(
            self.k1,
            self.b,
            idf,
            field,
            cache,
            self.idf_explain(collection_stats, term_stats),
            BM25Similarity::avg_field_length(collection_stats),
            boost,
        ))
    }
}

impl fmt::Display for BM25Similarity {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "BM25Similarity(k1: {}, b: {})", self.k1, self.b)
    }
}

struct BM25SimScorer {
    k1: f64,
    weight: f64,
    cache: Arc<[f64; 256]>,
    #[allow(dead_code)]
    norms: Option<Box<dyn NumericDocValues>>,
    norms_cache: Option<Arc<Vec<u8>>>,
}

impl BM25SimScorer {
    fn new(
        weight: &BM25SimWeight,
        norms: Option<Box<dyn NumericDocValues>>,
        norms_cache: Option<Arc<Vec<u8>>>,
    ) -> BM25SimScorer {
        BM25SimScorer {
            k1: weight.k1,
            weight: weight.weight,
            cache: Arc::clone(&weight.cache),
            norms,
            norms_cache,
        }
    }

    pub fn compute_score(&mut self, doc: i32, freq: f64) -> f64 {
        let mut norm = self.k1;
        if let Some(ref mut norms) = self.norms_cache {
            norm = self.cache[norms[doc as usize] as usize];
        }

        self.weight * (self.k1 + 1.0) * freq / (freq + norm)
    }
}

impl SimScorer for BM25SimScorer {
    fn score(&mut self, doc: DocId, freq: f64) -> f64 {
        self.compute_score(doc, freq)
    }

    fn compute_slop_factor(&self, distance: i32) -> f64 {
        BM25Similarity::sloppy_freq(distance)
    }
}

struct BM25SimWeight {
    k1: f64,
    #[allow(dead_code)]
    b: f64,
    idf: f64,
    field: String,
    cache: Arc<[f64; 256]>,
    boost: f64,
    weight: f64,
    idf_explanation: Explanation,
    avg_dl: f64,
}

impl BM25SimWeight {
    #[allow(clippy::too_many_arguments)]
    fn new(
        k1: f64,
        b: f64,
        idf: f64,
        field: String,
        cache: [f64; 256],
        idf_explanation: Explanation,
        avg_dl: f64,
        boost: f64,
    ) -> BM25SimWeight {
        let mut weight = BM25SimWeight {
            k1,
            b,
            idf,
            field,
            cache: Arc::new(cache),
            boost: 1.0,
            weight: 0.0,
            idf_explanation,
            avg_dl,
        };
        weight.do_normalize(boost);
        weight
    }

    fn explain_tf_norm(
        &self,
        doc: DocId,
        freq: Explanation,
        norms: Option<Box<dyn NumericDocValues>>,
    ) -> Result<Explanation> {
        let mut subs: Vec<Explanation> = vec![];

        let freq_value = freq.value();
        subs.push(freq);
        subs.push(Explanation::new(
            true,
            self.k1,
            "parameter k1".to_string(),
            vec![],
        ));

        match norms {
            Some(n) => {
                let doc_len = NORM_TABLE[n.get(doc)? as usize];
                subs.push(Explanation::new(
                    true,
                    self.b,
                    "parameter b".to_string(),
                    vec![],
                ));
                subs.push(Explanation::new(
                    true,
                    self.avg_dl,
                    "avgFieldLength".to_string(),
                    vec![],
                ));
                subs.push(Explanation::new(
                    true,
                    doc_len,
                    "fieldLength".to_string(),
                    vec![],
                ));

                Ok(Explanation::new(
                    true,
                    (freq_value * (self.k1 + 1.0f64))
                        / (freq_value
                            + self.k1
                                * (1.0f64 - self.b + self.b * (doc_len as f64) / self.avg_dl)),
                    "tfNorm, computed as (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * \
                     fieldLength / avgFieldLength)) from:"
                        .to_string(),
                    subs,
                ))
            }
            _ => {
                subs.push(Explanation::new(
                    true,
                    0.0f64,
                    "parameter b (norms omitted for field)".to_string(),
                    vec![],
                ));

                Ok(Explanation::new(
                    true,
                    (freq_value * (self.k1 + 1.0f64)) / (freq_value + self.k1),
                    "tfNorm, computed as (freq * (k1 + 1)) / (freq + k1) from:".to_string(),
                    subs,
                ))
            }
        }
    }

    fn explain_score(
        &self,
        doc: DocId,
        freq: Explanation,
        norms: Option<Box<dyn NumericDocValues>>,
    ) -> Result<Explanation> {
        let mut subs: Vec<Explanation> = vec![];

        let boost_explanation = Explanation::new(true, self.boost, "boost".to_string(), vec![]);
        let boost_value = boost_explanation.value();
        if (boost_value - 1.0).abs() < ::std::f64::EPSILON {
            subs.push(boost_explanation);
        }

        let idf_value = self.idf_explanation.value();
        subs.push(self.idf_explanation.clone());

        let freq_string = freq.to_string(0);
        let tf_explanation = self.explain_tf_norm(doc, freq, norms)?;
        let tf_value = tf_explanation.value();
        subs.push(tf_explanation);

        Ok(Explanation::new(
            true,
            boost_value * idf_value * tf_value,
            format!("score(doc={},freq={}), product of:", doc, freq_string),
            subs,
        ))
    }

    fn do_normalize(&mut self, boost: f64) {
        self.boost = boost;
        self.weight = self.idf * boost;
    }
}

impl<C: Codec> SimWeight<C> for BM25SimWeight {
    fn get_value_for_normalization(&self) -> f64 {
        self.weight * self.weight
    }

    fn normalize(&mut self, _query_norm: f64, boost: f64) {
        self.do_normalize(boost)
    }

    fn sim_scorer(&self, reader: &SearchLeafReader<C>) -> Result<Box<dyn SimScorer>> {
        let _norm = reader.norm_values(&self.field)?;
        let norm_cache = reader.norm_cache(&self.field);
        Ok(Box::new(BM25SimScorer::new(self, None, norm_cache)))
    }

    fn explain(
        &self,
        reader: &SearchLeafReader<C>,
        doc: DocId,
        freq: Explanation,
    ) -> Result<Explanation> {
        let norms = reader.norm_values(&self.field)?;
        self.explain_score(doc, freq, norms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::index::tests::MockLeafReader;

    // copy from Lucene TestBM25Similarity
    #[test]
    fn test_sane_norm_values() {
        for i in 0..256 {
            let len = BM25Similarity::decode_norm_value(i);
            assert!(len >= 0f64);
            assert!(!len.is_nan());
            assert!(!len.is_infinite());
            if i > 0 {
                assert!(len < BM25Similarity::decode_norm_value(i - 1));
            }
        }
    }

    #[test]
    fn test_idf() {
        let collection_stats = CollectionStatistics::new(String::from("world"), 0, 11, -1, 0, 0);
        let term_stats = vec![TermStatistics::new(Vec::new(), 1, -1)];
        assert!(
            (BM25Similarity::idf(&term_stats, &collection_stats) - (8f64).ln())
                < ::std::f64::EPSILON
        );

        let collection_stats = CollectionStatistics::new(String::from("world"), 0, 35, 32, -1, -1);
        let term_stats = vec![TermStatistics::new(Vec::new(), 1, -1)];
        assert!(
            (BM25Similarity::idf(&term_stats, &collection_stats) - (22f64).ln())
                < ::std::f64::EPSILON
        );
    }

    #[test]
    fn test_avg_field_length() {
        let collection_stats = CollectionStatistics::new(String::from("world"), 0, 11, 5, 0, -1);
        assert!((BM25Similarity::avg_field_length(&collection_stats) - 1f64) < ::std::f64::EPSILON);

        let collection_stats = CollectionStatistics::new(String::from("world"), 0, 3, 2, 8, -1);
        assert!((BM25Similarity::avg_field_length(&collection_stats) - 4f64) < ::std::f64::EPSILON);

        let collection_stats = CollectionStatistics::new(String::from("world"), 0, 3, -1, 9, -1);
        assert!((BM25Similarity::avg_field_length(&collection_stats) - 3f64) < ::std::f64::EPSILON);
    }

    #[test]
    fn test_bm25_similarity() {
        let collection_stats = CollectionStatistics::new(String::from("world"), 0, 32, 32, 120, -1);
        let term_stats = vec![TermStatistics::new(Vec::new(), 1, -1)];
        let bm25_sim = BM25Similarity::new(1.2, 0.75);
        let sim_weight = bm25_sim.compute_weight(&collection_stats, &term_stats, None, 1.0f64);

        assert!((sim_weight.get_value_for_normalization() - 9.554_543_5f64) < ::std::f64::EPSILON);

        let leaf_reader = MockLeafReader::new(1);
        let mut sim_scorer = sim_weight.sim_scorer(&leaf_reader).unwrap();

        // same field length
        let score1 = sim_scorer.score(1, 100.0);
        let score2 = sim_scorer.score(1, 20.0);

        assert!(score1 > score2);

        // same term_freq
        let score1 = sim_scorer.score(1, 10.0);
        let score2 = sim_scorer.score(2, 10.0);

        assert!(score1 > score2);
    }
}
