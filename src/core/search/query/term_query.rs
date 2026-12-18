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

use error::Result;

use std::fmt;

use core::codec::Codec;
use core::codec::{PostingIterator, PostingIteratorFlags};
use core::doc::Term;
use core::index::reader::LeafReaderContext;
use core::search::explanation::Explanation;
use core::search::query::{Query, Weight};
use core::search::scorer::{Scorer, TermScorer};
use core::search::searcher::SearchPlanBuilder;
use core::search::similarity::{SimWeight, Similarity};
use core::search::statistics::{CollectionStatistics, TermStatistics};
use core::search::DocIterator;

use core::util::{DocId, KeyedContext};

pub const TERM: &str = "term";

/// A Query that matches documents containing a term.
///
/// This may be combined with other terms with a
/// [`BooleanQuery`](../search/struct.BooleanQuery.html)
#[derive(Clone, Debug, PartialEq)]
pub struct TermQuery {
    pub term: Term,
    pub boost: f64,
    pub ctx: Option<KeyedContext>,
}

impl TermQuery {
    pub fn new<T: Into<Option<KeyedContext>>>(term: Term, boost: f64, ctx: T) -> TermQuery {
        let ctx = ctx.into();
        TermQuery { term, boost, ctx }
    }

    #[inline]
    pub fn term(&self) -> &Term {
        &self.term
    }
}

impl<C: Codec> Query<C> for TermQuery {
    fn create_weight(
        &self,
        searcher: &dyn SearchPlanBuilder<C>,
        needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        let max_doc = searcher.max_doc() as i64;

        let term_stats = if needs_scores {
            vec![searcher.term_statistics(&self.term)?]
        } else {
            vec![TermStatistics::new(self.term.bytes.clone(), max_doc, -1)]
        };

        let collection_stats = if needs_scores {
            if let Some(stat) = searcher.collections_statistics(&self.term.field) {
                stat.clone()
            } else {
                CollectionStatistics::new(self.term.field.clone(), 0, max_doc, -1, -1, -1)
            }
        } else {
            CollectionStatistics::new(self.term.field.clone(), 0, max_doc, -1, -1, -1)
        };

        let similarity = searcher.similarity(&self.term.field, needs_scores);
        let sim_weight = similarity.compute_weight(
            &collection_stats,
            &term_stats,
            self.ctx.as_ref(),
            self.boost,
        );
        Ok(Box::new(TermWeight::new(
            self.term.clone(),
            self.boost,
            similarity,
            sim_weight,
            needs_scores,
        )))
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        vec![self.clone()]
    }

    fn as_any(&self) -> &dyn (::std::any::Any) {
        self
    }
}

impl fmt::Display for TermQuery {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "TermQuery(field: {}, term: {}, boost: {})",
            &self.term.field(),
            &self.term.text().unwrap(),
            self.boost
        )
    }
}

struct TermWeight<C: Codec> {
    term: Term,
    boost: f64,
    similarity: Box<dyn Similarity<C>>,
    sim_weight: Box<dyn SimWeight<C>>,
    needs_scores: bool,
}

impl<C: Codec> TermWeight<C> {
    pub fn new(
        term: Term,
        boost: f64,
        similarity: Box<dyn Similarity<C>>,
        sim_weight: Box<dyn SimWeight<C>>,
        needs_scores: bool,
    ) -> TermWeight<C> {
        TermWeight {
            term,
            boost,
            similarity,
            sim_weight,
            needs_scores,
        }
    }
}

impl<C: Codec> Weight<C> for TermWeight<C> {
    fn create_scorer(&self, reader: &LeafReaderContext<'_, C>) -> Result<Option<Box<dyn Scorer>>> {
        let _norms = reader.reader.norm_values(&self.term.field);
        let sim_scorer = self.sim_weight.sim_scorer(reader.reader)?;

        let flags = if self.needs_scores {
            PostingIteratorFlags::FREQS
        } else {
            PostingIteratorFlags::NONE
        };

        if let Some(postings_iterator) = reader.reader.postings(&self.term, flags as i32)? {
            Ok(Some(Box::new(TermScorer::new(
                sim_scorer,
                postings_iterator,
            ))))
        } else {
            Ok(None)
        }
    }

    fn query_type(&self) -> &'static str {
        TERM
    }

    fn normalize(&mut self, norm: f64, boost: f64) {
        self.sim_weight.normalize(norm, boost * self.boost)
    }

    fn value_for_normalization(&self) -> f64 {
        self.sim_weight.get_value_for_normalization()
    }

    fn needs_scores(&self) -> bool {
        self.needs_scores
    }

    fn explain(&self, reader: &LeafReaderContext<'_, C>, doc: DocId) -> Result<Explanation> {
        let flags = if self.needs_scores {
            PostingIteratorFlags::FREQS
        } else {
            PostingIteratorFlags::NONE
        };

        if let Some(mut postings_iterator) = reader.reader.postings(&self.term, flags as i32)? {
            let new_doc = postings_iterator.advance(doc);
            if new_doc == doc {
                let freq = postings_iterator.freq() as f64;

                let freq_expl = Explanation::new(true, freq, format!("termFreq={}", freq), vec![]);
                let score_expl = self.sim_weight.explain(reader.reader, doc, freq_expl)?;

                return Ok(Explanation::new(
                    true,
                    score_expl.value(),
                    format!(
                        "weight({} in {}) [{}], result of:",
                        self, doc, self.similarity
                    ),
                    vec![score_expl],
                ));
            }
        }
        Ok(Explanation::new(
            false,
            0f64,
            "no matching term".to_string(),
            vec![],
        ))
    }
}

impl<C: Codec> fmt::Display for TermWeight<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "TermWeight(field: {}, term: {}, boost: {}, similarity: {}, need_score: {})",
            &self.term.field(),
            &self.term.text().unwrap(),
            self.boost,
            &self.similarity,
            self.needs_scores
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
    use core::search::query::MatchAllDocsQuery;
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
    fn test_term_weight() {
        // create index directory
        let dir_name = "/tmp/term_weight";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "the quick brown fox jumps over the lazy dog";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "the quick red fox jumps over the sleepy cat";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "the quick brown fox jumps over the lazy dog";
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
            let term_query: TermQuery = TermQuery::new(
                Term::new("title".into(), "cat".as_bytes().to_vec()),
                1.0,
                None,
            );
            println!("term_query = {}", term_query);

            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&term_query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 1);

            let reader = writer.get_reader(true, false).unwrap();
            let term_weight = term_query.create_weight(&index_searcher, true).unwrap();
            println!("term_weight = {}", term_weight);
            for reader in reader.leaves() {
                let explanation = term_weight.explain(&reader, 1).unwrap().to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = term_weight.query_type();
            assert_eq!(query_type, "term");
            let needs_scores = term_weight.needs_scores();
            assert_eq!(needs_scores, true);
        }

        {
            let term_query: TermQuery = TermQuery::new(
                Term::new("title".into(), "dogg".as_bytes().to_vec()),
                1.0,
                None,
            );
            println!("term_query = {}", term_query);

            let mut collector = TopDocsCollector::new(10);
            index_searcher.search(&term_query, &mut collector).unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 0);

            let reader = writer.get_reader(true, false).unwrap();
            let term_weight = term_query.create_weight(&index_searcher, true).unwrap();
            println!("term_weight = {}", term_weight);
            for reader in reader.leaves() {
                let explanation = term_weight.explain(&reader, 0).unwrap().to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = term_weight.query_type();
            assert_eq!(query_type, "term");
            let needs_scores = term_weight.needs_scores();
            assert_eq!(needs_scores, true);
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_searcher_parallel_with_term() {
        // create index directory
        let dir_name = "/tmp/test_searcher_parallel_with_term";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "the quick brown fox jumps over the lazy dog";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "the quick red fox jumps over the sleepy cat";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "the quick brown fox jumps over the lazy dog";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let mut index_searcher = DefaultIndexSearcher::new(Arc::new(reader));
        index_searcher.with_thread_pool(2);

        {
            let term_query: TermQuery = TermQuery::new(
                Term::new("title".into(), "quick".as_bytes().to_vec()),
                1.0,
                None,
            );
            assert_eq!(3, index_searcher.count(&term_query).unwrap());
            let explain = index_searcher.explain(&term_query, 0).unwrap();
            println!("explain = {:}", explain.to_string(2));
        }

        {
            let match_all_query = MatchAllDocsQuery;
            assert_eq!(3, index_searcher.count(&match_all_query).unwrap());
        }

        close_dir(dir_name).unwrap();
    }
}
