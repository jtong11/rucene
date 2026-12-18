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

use core::codec::Codec;
use core::index::reader::LeafReaderContext;
use core::search::explanation::Explanation;
use core::search::query::{Query, TermQuery, Weight};
use core::search::scorer::{ConstantScoreScorer, Scorer};
use core::search::searcher::SearchPlanBuilder;
use core::search::{DocIterator, NO_MORE_DOCS};
use core::util::DocId;
use error::Result;
use std::fmt;

pub const MATCH_ALL: &str = "match_all";

/// A query that matches all documents.
pub struct MatchAllDocsQuery;

impl<C: Codec> Query<C> for MatchAllDocsQuery {
    fn create_weight(
        &self,
        _searcher: &dyn SearchPlanBuilder<C>,
        _needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        Ok(Box::new(MatchAllDocsWeight::default()))
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        vec![]
    }

    fn as_any(&self) -> &dyn (::std::any::Any) {
        self
    }
}

impl fmt::Display for MatchAllDocsQuery {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MatchAllDocsQuery()")
    }
}

struct MatchAllDocsWeight {
    weight: f64,
    norm: f64,
}

impl Default for MatchAllDocsWeight {
    fn default() -> Self {
        MatchAllDocsWeight {
            weight: 0f64,
            norm: 1f64,
        }
    }
}

impl<C: Codec> Weight<C> for MatchAllDocsWeight {
    fn create_scorer(
        &self,
        leaf_reader: &LeafReaderContext<'_, C>,
    ) -> Result<Option<Box<dyn Scorer>>> {
        let max_doc = leaf_reader.reader.max_doc();
        Ok(Some(Box::new(ConstantScoreScorer {
            score: self.weight,
            iterator: AllDocsIterator::new(max_doc),
            cost: max_doc as usize,
        })))
    }

    fn query_type(&self) -> &'static str {
        MATCH_ALL
    }

    fn normalize(&mut self, norm: f64, boost: f64) {
        self.norm = norm;
        self.weight = norm * boost;
    }

    fn value_for_normalization(&self) -> f64 {
        self.weight * self.weight
    }

    fn needs_scores(&self) -> bool {
        false
    }

    fn explain(&self, _reader: &LeafReaderContext<'_, C>, _doc: DocId) -> Result<Explanation> {
        Ok(Explanation::new(
            true,
            self.weight,
            format!("{}, product of:", self),
            vec![
                Explanation::new(true, self.weight, "boost".to_string(), vec![]),
                Explanation::new(true, self.norm, "queryNorm".to_string(), vec![]),
            ],
        ))
    }
}

impl fmt::Display for MatchAllDocsWeight {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MatchAllDocsWeight()")
    }
}

/// a `DocIterator` for all docs
pub struct AllDocsIterator {
    doc: DocId,
    max_doc: DocId,
}

impl AllDocsIterator {
    pub fn new(max_doc: DocId) -> AllDocsIterator {
        assert!(max_doc >= 0);
        AllDocsIterator { doc: -1, max_doc }
    }
}

impl Scorer for AllDocsIterator {
    fn score(&mut self) -> f64 {
        1.0f64
    }
}

impl DocIterator for AllDocsIterator {
    fn doc_id(&self) -> DocId {
        self.doc
    }

    fn next(&mut self) -> DocId {
        let target = self.doc + 1;
        self.advance(target)
    }

    fn advance(&mut self, target: DocId) -> DocId {
        self.doc = if target >= self.max_doc {
            NO_MORE_DOCS
        } else {
            target
        };
        self.doc
    }

    fn cost(&self) -> usize {
        1usize.max(self.max_doc as usize)
    }
}

pub const CONSTANT: &str = "constant";

/// A query that wraps another query and simply returns a constant score equal to
/// 1 for every document that matches the query.
///
/// It therefore simply strips of all scores and always returns 1.
pub struct ConstantScoreQuery<C: Codec> {
    pub query: Box<dyn Query<C>>,
    boost: f64,
}

impl<C: Codec> ConstantScoreQuery<C> {
    pub fn new(query: Box<dyn Query<C>>) -> ConstantScoreQuery<C> {
        ConstantScoreQuery { query, boost: 0f64 }
    }

    pub fn with_boost(query: Box<dyn Query<C>>, boost: f64) -> ConstantScoreQuery<C> {
        ConstantScoreQuery { query, boost }
    }

    pub fn get_raw_query(&self) -> &dyn Query<C> {
        self.query.as_ref()
    }
}

impl<C: Codec> fmt::Display for ConstantScoreQuery<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "ConstantScoreQuery(sub_query: {}, weight: {})",
            self.query, self.boost
        )
    }
}

impl<C: Codec> Query<C> for ConstantScoreQuery<C> {
    fn create_weight(
        &self,
        searcher: &dyn SearchPlanBuilder<C>,
        needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        let weight = searcher.create_weight(self.query.as_ref(), false)?;
        if needs_scores {
            Ok(Box::new(ConstantScoreWeight::new(weight, self.boost)))
        } else {
            Ok(weight)
        }
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        vec![]
    }

    fn as_any(&self) -> &dyn (::std::any::Any) {
        self
    }
}

struct ConstantScoreWeight<C: Codec> {
    sub_weight: Box<dyn Weight<C>>,
    query_norm: f64,
    query_weight: f64,
}

impl<C: Codec> ConstantScoreWeight<C> {
    pub fn new(sub_weight: Box<dyn Weight<C>>, boost: f64) -> ConstantScoreWeight<C> {
        ConstantScoreWeight {
            sub_weight,
            query_weight: boost,
            query_norm: 1.0f64,
        }
    }
}

impl<C: Codec> Weight<C> for ConstantScoreWeight<C> {
    fn create_scorer(&self, reader: &LeafReaderContext<'_, C>) -> Result<Option<Box<dyn Scorer>>> {
        if let Some(inner_scorer) = self.sub_weight.create_scorer(reader)? {
            let cost = inner_scorer.cost();
            Ok(Some(Box::new(ConstantScoreScorer {
                score: self.query_weight,
                iterator: inner_scorer,
                cost,
            })))
        } else {
            Ok(None)
        }
    }

    fn query_type(&self) -> &'static str {
        CONSTANT
    }

    fn normalize(&mut self, norm: f64, boost: f64) {
        self.query_weight = norm * boost;
        self.query_norm = norm;
    }

    fn value_for_normalization(&self) -> f64 {
        self.query_weight * self.query_weight
    }

    fn needs_scores(&self) -> bool {
        false
    }

    fn explain(&self, reader: &LeafReaderContext<'_, C>, doc: DocId) -> Result<Explanation> {
        let exists = if let Some(mut iterator) = self.sub_weight.create_scorer(reader)? {
            iterator.advance(doc) == doc
        } else {
            false
        };

        if exists {
            Ok(Explanation::new(
                true,
                self.query_weight,
                format!("{}, product of:", self.sub_weight),
                vec![
                    Explanation::new(true, self.query_weight, "boost".to_string(), vec![]),
                    Explanation::new(true, self.query_norm, "queryNorm".to_string(), vec![]),
                ],
            ))
        } else {
            Ok(Explanation::new(
                false,
                0.0f64,
                format!("{} doesn't match id {}", self.sub_weight, doc),
                vec![],
            ))
        }
    }
}

impl<C: Codec> fmt::Display for ConstantScoreWeight<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "ConstantScoreWeight(sub_weight: {}, query_weight: {}, query_norm: {})",
            self.sub_weight, self.query_weight, self.query_norm
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use core::analysis::WhitespaceTokenizer;
    use core::doc::{Field, FieldType, Fieldable, IndexOptions};
    use core::index::writer::{IndexWriter, IndexWriterConfig};
    use core::search::collector::TopDocsCollector;
    use core::search::{DefaultIndexSearcher, IndexSearcher};
    use core::store::directory::{close_dir, open_dir};

    use core::index::reader::IndexReader;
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
    fn test_constant_score_query() {
        // create index directory
        let dir_name = "/tmp/constant_score_query";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "two";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "three four";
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
            let match_all_query = MatchAllDocsQuery;
            let constant_score_query = ConstantScoreQuery::new(Box::new(match_all_query));
            println!("constant_score_query = {}", constant_score_query);

            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&constant_score_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 3);

            let constant_socre_weight = constant_score_query
                .create_weight(&index_searcher, true)
                .unwrap();
            println!("constant_score_weight = {}", constant_socre_weight);
            let reader = writer.get_reader(true, false).unwrap();
            for reader in reader.leaves() {
                let explanation = constant_socre_weight
                    .explain(&reader, 0)
                    .unwrap()
                    .to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = constant_socre_weight.query_type();
            assert_eq!(query_type, "constant");
            let needs_scores = constant_socre_weight.needs_scores();
            assert_eq!(needs_scores, false);
        }
        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_match_all_query() {
        // create index directory
        let dir_name = "/tmp/match_all_query";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "one";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "two";
            doc.push(Box::new(new_index_text_field("title".into(), text.into())));
            // add the document
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let text = "three four";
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
            let match_all_query = MatchAllDocsQuery;

            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&match_all_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 3);

            let match_all_weight = match_all_query
                .create_weight(&index_searcher, true)
                .unwrap();
            println!("match_all_weight = {}", match_all_weight);
            let reader = writer.get_reader(true, false).unwrap();
            for reader in reader.leaves() {
                let explanation = match_all_weight.explain(&reader, 0).unwrap().to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = match_all_weight.query_type();
            assert_eq!(query_type, "match_all");
            let needs_scores = match_all_weight.needs_scores();
            assert_eq!(needs_scores, false);
        }

        close_dir(dir_name).unwrap();
    }
}
