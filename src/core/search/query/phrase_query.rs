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

use std::boxed::Box;
use std::fmt;

use core::codec::Codec;
use core::codec::PostingIteratorFlags;
use core::codec::{TermIterator, Terms};
use core::doc::Term;
use core::index::reader::LeafReaderContext;
use core::search::explanation::Explanation;
use core::search::query::{Query, TermQuery, Weight};
use core::search::scorer::{ExactPhraseScorer, PostingsAndFreq, Scorer, SloppyPhraseScorer};
use core::search::searcher::SearchPlanBuilder;
use core::search::similarity::{SimWeight, Similarity};
use core::search::statistics::{CollectionStatistics, TermStatistics};
use core::search::DocIterator;
use core::util::{DocId, KeyedContext};
use error::{ErrorKind, Result};

pub const PHRASE: &str = "phrase";

/// A Query that matches documents containing a particular sequence of terms.
///
/// A PhraseQuery is built by QueryParser for input like `"new york"`.
///
/// This query may be combined with other terms or queries with a {@link BooleanQuery}.
///
/// *NOTE*:
/// All terms in the phrase must match, even those at the same position. If you
/// have terms at the same position, perhaps synonyms, you probably want `MultiPhraseQuery`
/// instead which only requires one term at a position to match.
///
/// Also, Leading holes don't have any particular meaning for this query
/// and will be ignored.
#[derive(Clone, Debug)]
pub struct PhraseQuery {
    field: String,
    terms: Vec<Term>,
    positions: Vec<i32>,
    slop: i32,
    ctx: Option<KeyedContext>,
    ctxs: Option<Vec<KeyedContext>>,
}

impl PhraseQuery {
    pub fn new<T: Into<Option<Vec<KeyedContext>>>, S: Into<Option<KeyedContext>>>(
        terms: Vec<Term>,
        positions: Vec<i32>,
        slop: i32,
        ctx: S,
        ctxs: T,
    ) -> Result<PhraseQuery> {
        let ctx = ctx.into();
        let ctxs = ctxs.into();
        debug_assert_eq!(
            terms.len(),
            positions.len(),
            "Must have as many terms as positions"
        );
        debug_assert_eq!(
            terms.len(),
            ctxs.as_ref().map(Vec::len).unwrap_or_else(|| terms.len()),
            "Must have as many terms as positions"
        );
        assert!(slop >= 0, "Slop must be >= 0, got {}", slop);
        if terms.len() < 2 {
            bail!(ErrorKind::IllegalArgument(
                "phrase query terms should not be less than 2!".into()
            ));
        }
        for i in 1..terms.len() {
            debug_assert_eq!(
                terms[i - 1].field,
                terms[i].field,
                "All terms should have the same field"
            );
        }
        for pos in &positions {
            debug_assert!(*pos >= 0, "Positions must be >= 0, got {}", pos);
        }
        for i in 1..positions.len() {
            debug_assert!(
                positions[i - 1] <= positions[i],
                "Positions should not go backwards, got {} before {}",
                positions[i - 1],
                positions[i]
            );
        }
        // normalize positions
        let mut positions = positions;
        let first = positions[0];
        for pos in &mut positions {
            *pos -= first;
        }

        let field = terms[0].field.clone();

        Ok(PhraseQuery {
            field,
            terms,
            positions,
            slop,
            ctx,
            ctxs,
        })
    }

    pub fn build<T: Into<Option<Vec<KeyedContext>>>, S: Into<Option<KeyedContext>>>(
        terms: Vec<Term>,
        slop: i32,
        ctx: S,
        ctxs: T,
    ) -> Result<PhraseQuery> {
        let positions = Self::increment_positions(terms.len());
        Self::new(terms, positions, slop, ctx, ctxs)
    }

    fn increment_positions(length: usize) -> Vec<i32> {
        (0..length as i32).collect()
    }
}

impl<C: Codec> Query<C> for PhraseQuery {
    fn create_weight(
        &self,
        searcher: &dyn SearchPlanBuilder<C>,
        needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        debug_assert!(
            self.positions.len() >= 2,
            "PhraseWeight does not support less than 2 terms, call rewrite first"
        );
        debug_assert_eq!(
            self.positions[0], 0,
            "PhraseWeight requires that the first position is 0, call rewrite first"
        );

        let max_doc = i64::from(searcher.max_doc());
        let mut term_stats: Vec<TermStatistics> = Vec::with_capacity(self.terms.len());

        for i in 0..self.terms.len() {
            if needs_scores {
                term_stats.push(searcher.term_statistics(&self.terms[i])?);
            } else {
                term_stats.push(TermStatistics::new(
                    self.terms[i].bytes.clone(),
                    max_doc,
                    -1,
                ));
            };
        }

        let collection_stats = if needs_scores {
            if let Some(stat) = searcher.collections_statistics(&self.field) {
                stat.clone()
            } else {
                CollectionStatistics::new(self.field.clone(), 0, max_doc, -1, -1, -1)
            }
        } else {
            CollectionStatistics::new(self.field.clone(), 0, max_doc, -1, -1, -1)
        };

        let similarity = searcher.similarity(&self.field, needs_scores);

        let sim_weight =
            similarity.compute_weight(&collection_stats, &term_stats, self.ctx.as_ref(), 1.0f64);

        Ok(Box::new(PhraseWeight::new(
            self.field.clone(),
            self.terms.clone(),
            self.positions.clone(),
            self.slop,
            similarity,
            sim_weight,
            needs_scores,
        )))
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        let mut term_query_list: Vec<TermQuery> = vec![];
        let ctxs = self
            .ctxs
            .as_ref()
            .map(|ctxs| Clone::clone(ctxs).into_iter().map(Some).collect())
            .unwrap_or_else(|| vec![None; self.terms.len()]);

        for (term, ctx) in self.terms.iter().zip(ctxs.into_iter()) {
            term_query_list.push(TermQuery::new(term.clone(), 1.0f64, ctx));
        }

        term_query_list
    }

    fn as_any(&self) -> &dyn (::std::any::Any) {
        self
    }
}

impl fmt::Display for PhraseQuery {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "PhraseQuery(field: {}, terms: {:?}, positions: {:?}, slop: {})",
            &self.field, &self.terms, &self.positions, self.slop,
        )
    }
}

pub static TERM_POSNS_SEEK_OPS_PER_DOC: i32 = 128;
pub static TERM_OPS_PER_POS: i32 = 7;

struct PhraseWeight<C: Codec> {
    field: String,
    terms: Vec<Term>,
    positions: Vec<i32>,
    slop: i32,
    similarity: Box<dyn Similarity<C>>,
    sim_weight: Box<dyn SimWeight<C>>,
    needs_scores: bool,
}

impl<C: Codec> PhraseWeight<C> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        field: String,
        terms: Vec<Term>,
        positions: Vec<i32>,
        slop: i32,
        similarity: Box<dyn Similarity<C>>,
        sim_weight: Box<dyn SimWeight<C>>,
        needs_scores: bool,
    ) -> PhraseWeight<C> {
        PhraseWeight {
            field,
            terms,
            positions,
            slop,
            similarity,
            sim_weight,
            needs_scores,
        }
    }
}

impl<C: Codec> Weight<C> for PhraseWeight<C> {
    fn create_scorer(&self, reader: &LeafReaderContext<'_, C>) -> Result<Option<Box<dyn Scorer>>> {
        debug_assert!(!self.terms.len() >= 2);

        let mut postings_freqs = Vec::with_capacity(self.terms.len());
        let mut term_iter = if let Some(field_terms) = reader.reader.terms(&self.field)? {
            debug_assert!(
                field_terms.has_positions()?,
                "field {} was indexed without position data; cannot run PhraseQuery (phrase={:?})",
                self.field,
                self.terms
            );
            field_terms.iterator()?
        } else {
            return Ok(None);
        };

        for i in 0..self.terms.len() {
            if !term_iter.seek_exact(self.terms[i].bytes.as_ref())? {
                return Err(format!(
                    "term={} does not exist",
                    String::from_utf8(self.terms[i].bytes.clone())?
                )
                .into());
            }

            postings_freqs.push(PostingsAndFreq::new(
                term_iter.postings_with_flags(PostingIteratorFlags::POSITIONS)?,
                self.positions[i],
                &self.terms[i],
            ));
        }

        let sim_scorer = self.sim_weight.sim_scorer(reader.reader)?;
        let scorer: Box<dyn Scorer> = if self.slop == 0 {
            // sort by increasing docFreq order
            // optimize exact case

            postings_freqs.sort();
            Box::new(ExactPhraseScorer::new(
                postings_freqs,
                sim_scorer,
                self.needs_scores,
            ))
        } else {
            Box::new(SloppyPhraseScorer::new(
                postings_freqs,
                self.slop,
                sim_scorer,
                self.needs_scores,
            ))
        };
        Ok(Some(scorer))
    }

    fn query_type(&self) -> &'static str {
        PHRASE
    }

    fn normalize(&mut self, norm: f64, boost: f64) {
        self.sim_weight.normalize(norm, boost)
    }

    fn value_for_normalization(&self) -> f64 {
        self.sim_weight.get_value_for_normalization()
    }

    fn needs_scores(&self) -> bool {
        self.needs_scores
    }

    fn explain(&self, reader: &LeafReaderContext<'_, C>, doc: DocId) -> Result<Explanation> {
        debug_assert!(!self.terms.len() >= 2);

        let mut matched = true;
        let mut postings_freqs = Vec::with_capacity(self.terms.len());
        let mut term_iter = if let Some(field_terms) = reader.reader.terms(&self.field)? {
            debug_assert!(
                field_terms.has_positions()?,
                "field {} was indexed without position data; cannot run PhraseQuery (phrase={:?})",
                self.field,
                self.terms
            );
            Some(field_terms.iterator()?)
        } else {
            matched = false;
            None
        };

        for i in 0..self.terms.len() {
            if let Some(ref mut term_iter) = term_iter {
                term_iter.seek_exact(self.terms[i].bytes.as_ref())?;

                postings_freqs.push(PostingsAndFreq::new(
                    term_iter.postings_with_flags(PostingIteratorFlags::POSITIONS)?,
                    self.positions[i],
                    &self.terms[i],
                ));
            }
        }

        if matched {
            let sim_scorer = self.sim_weight.sim_scorer(reader.reader)?;
            if self.slop == 0 {
                postings_freqs.sort();
                let mut scorer =
                    ExactPhraseScorer::new(postings_freqs, sim_scorer, self.needs_scores);

                if scorer.advance(doc) == doc {
                    let freq = scorer.freq() as f64;
                    let freq_expl =
                        Explanation::new(true, freq, format!("phraseFreq={}", freq), vec![]);
                    let score_expl = self.sim_weight.explain(reader.reader, doc, freq_expl)?;

                    return Ok(Explanation::new(
                        true,
                        score_expl.value(),
                        format!("weight({} in {}), result of:", self, doc),
                        vec![score_expl],
                    ));
                }
            } else {
                let mut scorer = SloppyPhraseScorer::new(
                    postings_freqs,
                    self.slop,
                    sim_scorer,
                    self.needs_scores,
                );

                if scorer.advance(doc) == doc {
                    let freq = scorer.sloppy_freq();
                    let freq_expl =
                        Explanation::new(true, freq, format!("phraseFreq={}", freq), vec![]);
                    let score_expl = self.sim_weight.explain(reader.reader, doc, freq_expl)?;

                    return Ok(Explanation::new(
                        true,
                        score_expl.value(),
                        format!("weight({} in {}), result of:", self, doc),
                        vec![score_expl],
                    ));
                }
            }
        }

        Ok(Explanation::new(
            false,
            0.0f64,
            "no matching term".to_string(),
            vec![],
        ))
    }
}

impl<C: Codec> fmt::Display for PhraseWeight<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "PhraseWeight(field: {}, terms: {:?}, positions: {:?}, similarity: {}, need_score: {})",
            &self.field, &self.terms, &self.positions, &self.similarity, self.needs_scores
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use core::analysis::WhitespaceTokenizer;
    use core::doc::{Field, FieldType, Fieldable, IndexOptions, Term};
    use core::index::writer::{IndexWriter, IndexWriterConfig};
    use core::search::collector::TopDocsCollector;
    use core::search::{DefaultIndexSearcher, IndexSearcher};
    use core::store::directory::{close_dir, open_dir};

    use core::index::reader::IndexReader;
    use core::search::query::BooleanQuery;
    use std::io;
    use std::sync::Arc;

    fn indexed_text_field_type() -> FieldType {
        let mut field_type = FieldType::default();
        field_type.index_options = IndexOptions::DocsAndFreqsAndPositionsAndOffsets;
        field_type.store_term_vectors = true;
        field_type.store_term_vector_offsets = true;
        field_type.store_term_vector_positions = true;
        field_type
    }

    fn new_index_text_field(field_name: String, text: String) -> Field {
        let token_stream = WhitespaceTokenizer::new(Box::new(StringReader::new(text)));
        Field::new(
            field_name,
            indexed_text_field_type(),
            None,
            Some(Box::new(token_stream)),
        )
    }

    struct StringReader {
        text: String,
        index: usize,
    }

    impl StringReader {
        fn new(text: String) -> Self {
            StringReader { text, index: 0 }
        }
    }

    impl io::Read for StringReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let remain = buf.len().min(self.text.len() - self.index);
            if remain > 0 {
                buf[..remain]
                    .copy_from_slice(&self.text.as_bytes()[self.index..self.index + remain]);
                self.index += remain;
            }
            Ok(remain)
        }
    }

    #[test]
    fn test_non_existing_phrase() {
        // create index directory
        let dir_name = "/tmp/non_existing_phrase";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "phrase exist notexist exist found";
            doc.push(Box::new(new_index_text_field(
                "nonexist".into(),
                text.into(),
            )));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "phrase exist notexist exist found";
            doc.push(Box::new(new_index_text_field(
                "nonexist".into(),
                text.into(),
            )));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("nonexist".into(), "phrase".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "notexist".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "found".as_bytes().to_vec()),
                ],
                vec![0, 1, 2],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);
        }

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("nonexist".into(), "phrase".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "exist".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "exist".as_bytes().to_vec()),
                ],
                vec![0, 1, 2],
                1,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);
        }

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("nonexist".into(), "phrase".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "notexist".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "phrase".as_bytes().to_vec()),
                ],
                vec![0, 1, 2],
                1000,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);
        }

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("nonexist".into(), "phrase".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "exist".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "exist".as_bytes().to_vec()),
                    Term::new("nonexist".into(), "exist".as_bytes().to_vec()),
                ],
                vec![0, 1, 2, 3],
                1000,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_slop_scoring() {
        // create index directory
        let dir_name = "/tmp/slop_scoring";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "foo firstname lastname foo";
            doc.push(Box::new(new_index_text_field("field".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "foo firstname zzz lastname foo";
            doc.push(Box::new(new_index_text_field("field".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "foo firstname zzz yyy lastname foo";
            doc.push(Box::new(new_index_text_field("field".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("field".into(), "firstname".as_bytes().to_vec()),
                    Term::new("field".into(), "lastname".as_bytes().to_vec()),
                ],
                vec![0, 1],
                3,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 3);
            let topk = top_docs.score_docs();
            let score0 = &topk[0].score();
            let score1 = &topk[1].score();
            let score2 = &topk[2].score();
            let doc0 = &topk[0].doc_id();
            let doc1 = &topk[1].doc_id();
            let doc2 = &topk[2].doc_id();
            // println!("score: {} \n {} \n {} \n, doc: {} \n {} \n {}", score0, score1, score2,
            // doc0, doc1, doc2);
            assert_eq!(*doc0, 0);
            assert_eq!(*doc1, 1);
            assert_eq!(*doc2, 2);
            assert!(score0 > score1);
            assert!(score0 > score2);
            assert!(score1 > score2);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_phrase_query_in_conjunction_scorer() {
        // create index directory
        let dir_name = "/tmp/phrase_query_in_conjunction_scorer";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "marketing info";
            doc.push(Box::new(new_index_text_field("source".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "marketing info";
            doc.push(Box::new(new_index_text_field("source".into(), text.into())));
            let text = "foobar";
            doc.push(Box::new(new_index_text_field(
                "contents".into(),
                text.into(),
            )));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "map entry woo";
            doc.push(Box::new(new_index_text_field("fields".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "woo map entry";
            doc.push(Box::new(new_index_text_field("fields".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "map foobarword entry woo";
            doc.push(Box::new(new_index_text_field("fields".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let phrase_query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("source".into(), "marketing".as_bytes().to_vec()),
                    Term::new("source".into(), "info".as_bytes().to_vec()),
                ],
                vec![0, 1],
                0,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&phrase_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);

            let term_query: TermQuery = TermQuery::new(
                Term::new("contents".into(), "foobar".as_bytes().to_vec()),
                1.0,
                None,
            );

            let boolean_query = BooleanQuery::build(
                vec![Box::new(phrase_query), Box::new(term_query)],
                vec![],
                vec![],
                vec![],
                0,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&*boolean_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        {
            let term_query: TermQuery = TermQuery::new(
                Term::new("fields".into(), "woo".as_bytes().to_vec()),
                1.0,
                None,
            );
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&term_query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 3);

            let phrase_query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("fields".into(), "map".as_bytes().to_vec()),
                    Term::new("fields".into(), "entry".as_bytes().to_vec()),
                ],
                vec![0, 1],
                0,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&phrase_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);

            let boolean_query = BooleanQuery::build(
                vec![Box::new(phrase_query), Box::new(term_query)],
                vec![],
                vec![],
                vec![],
                0,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&*boolean_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);

            let term_query: TermQuery = TermQuery::new(
                Term::new("fields".into(), "woo".as_bytes().to_vec()),
                1.0,
                None,
            );

            let phrase_query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("fields".into(), "map".as_bytes().to_vec()),
                    Term::new("fields".into(), "entry".as_bytes().to_vec()),
                ],
                vec![0, 1],
                0,
                None,
                None,
            )
            .unwrap();

            let boolean_query = BooleanQuery::build(
                vec![Box::new(term_query), Box::new(phrase_query)],
                vec![],
                vec![],
                vec![],
                0,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&*boolean_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_multiple_terms() {
        // create index directory
        let dir_name = "/tmp/multiple_terms";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one two three four five";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            // two total moves
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                    Term::new("title".into(), "three".as_bytes().to_vec()),
                    Term::new("title".into(), "five".as_bytes().to_vec()),
                ],
                vec![0, 1, 2],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        {
            // it takes six moves to match this phrase
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "five".as_bytes().to_vec()),
                    Term::new("title".into(), "three".as_bytes().to_vec()),
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                ],
                vec![0, 1, 2],
                5,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);
        }

        {
            // it takes six moves to match this phrase
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "five".as_bytes().to_vec()),
                    Term::new("title".into(), "three".as_bytes().to_vec()),
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                ],
                vec![0, 1, 2],
                6,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_order_doesnt_matter() {
        // create index directory
        let dir_name = "/tmp/order_doesnt_matter";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one two three four five";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            // must be at least two for reverse order match
            // just sloppy enough
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "two".as_bytes().to_vec()),
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                ],
                vec![0, 1],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        {
            // not sloppy enough
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "three".as_bytes().to_vec()),
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                ],
                vec![0, 1],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_slop1() {
        // create index directory
        let dir_name = "/tmp/slop1";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one two three four five";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            // Ensures slop of 1 works with terms in order.
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                    Term::new("title".into(), "two".as_bytes().to_vec()),
                ],
                vec![0, 1],
                1,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        {
            // Ensures slop of 1 does not work for phrases out of order;
            // must be at least 2.
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "two".as_bytes().to_vec()),
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                ],
                vec![0, 1],
                1,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_exact() {
        // create index directory
        let dir_name = "/tmp/exact";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one two three four five";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            // exact match
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "four".as_bytes().to_vec()),
                    Term::new("title".into(), "five".as_bytes().to_vec()),
                ],
                vec![0, 1],
                0,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        {
            // reverse not exact
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "two".as_bytes().to_vec()),
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                ],
                vec![0, 1],
                0,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_barely_close_enough() {
        // create index directory
        let dir_name = "/tmp/barely_clost_enough";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one two three four five";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                    Term::new("title".into(), "five".as_bytes().to_vec()),
                ],
                vec![0, 1],
                3,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_not_close_enough() {
        // create index directory
        let dir_name = "/tmp/not_clost_enough";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one two three four five";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "one".as_bytes().to_vec()),
                    Term::new("title".into(), "five".as_bytes().to_vec()),
                ],
                vec![0, 1],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_rpt_group() {
        // create index directory
        let dir_name = "/tmp/rpt_group";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "b a c b a d a b e";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "a".as_bytes().to_vec()),
                    Term::new("title".into(), "c".as_bytes().to_vec()),
                    Term::new("title".into(), "d".as_bytes().to_vec()),
                    Term::new("title".into(), "b".as_bytes().to_vec()),
                    Term::new("title".into(), "b".as_bytes().to_vec()),
                    Term::new("title".into(), "e".as_bytes().to_vec()),
                    Term::new("title".into(), "a".as_bytes().to_vec()),
                ],
                vec![0, 1, 2, 3, 4, 5, 6],
                3,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn phrase_query() {
        // create index directory
        let dir_name = "/tmp/phrase_query";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "The quick brown fox jumps over a lazy dog";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "The quick fox jumps over a lazy dog";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "The fox jumps quick over a lazy dog";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }
        // flush to disk
        writer.commit().unwrap();

        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            // search slop 0
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "quick".as_bytes().to_vec()),
                    Term::new("title".into(), "fox".as_bytes().to_vec()),
                ],
                vec![0, 1],
                0,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);
        }

        {
            // search slop 1
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "quick".as_bytes().to_vec()),
                    Term::new("title".into(), "fox".as_bytes().to_vec()),
                ],
                vec![0, 1],
                1,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);
        }

        {
            // search slop 2
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "quick".as_bytes().to_vec()),
                    Term::new("title".into(), "fox".as_bytes().to_vec()),
                ],
                vec![0, 1],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);
        }

        {
            // search slop 3
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "quick".as_bytes().to_vec()),
                    Term::new("title".into(), "fox".as_bytes().to_vec()),
                ],
                vec![0, 1],
                3,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 3);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_phrase_weight() {
        // create index directory
        let dir_name = "/tmp/phrase_weights";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "a b c b a f g";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let query: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "f".as_bytes().to_vec()),
                    Term::new("title".into(), "g".as_bytes().to_vec()),
                ],
                vec![0, 1],
                2,
                None,
                None,
            )
            .unwrap();
            println!("phrase_query = {}", query);

            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);

            let reader = writer.get_reader(true, false).unwrap();
            let phrase_weight = query.create_weight(&index_searcher, true).unwrap();
            println!("phrase_weight = {}", phrase_weight);
            for reader in reader.leaves() {
                let explanation = phrase_weight.explain(&reader, 1).unwrap().to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = phrase_weight.query_type();
            assert_eq!(query_type, "phrase");
            let needs_scores = phrase_weight.needs_scores();
            assert_eq!(needs_scores, true);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_phrase_query_with_a_special_case() {
        // create index directory
        let dir_name = "/tmp/test_phrase_query_with_a_special_case";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "a b c b a f g";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let query1: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "f".as_bytes().to_vec()),
                    Term::new("title".into(), "g".as_bytes().to_vec()),
                ],
                vec![0, 1],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query1, &mut collector).unwrap();
            let top_docs1 = collector.top_docs();
            let top1 = top_docs1.score_docs();
            let score1 = &top1[0].score();

            let query2: PhraseQuery = PhraseQuery::new(
                vec![
                    Term::new("title".into(), "c".as_bytes().to_vec()),
                    Term::new("title".into(), "b".as_bytes().to_vec()),
                ],
                vec![0, 1],
                2,
                None,
                None,
            )
            .unwrap();
            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&query2, &mut collector).unwrap();
            let top_docs2 = collector.top_docs();

            let top2 = top_docs2.score_docs();
            let score2 = &top2[0].score();
            println!("s1 = {} s2 = {}", score1, score2);
            assert_eq!(score1, score2);
        }

        close_dir(dir_name).unwrap();
    }
}
