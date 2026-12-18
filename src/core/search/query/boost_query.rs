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

use std::any::Any;

use std::fmt;

use core::codec::Codec;
use core::index::reader::LeafReaderContext;
use core::search::explanation::Explanation;
use core::search::query::{Query, TermQuery, Weight};
use core::search::scorer::Scorer;
use core::search::searcher::SearchPlanBuilder;
use core::util::DocId;

use error::Result;

const BOOST_QUERY: &str = "boost";

/// A `Query` wrapper that allows to give a boost to the wrapped query.
///
/// Boost values that are less than one will give less importance to this
/// query compared to other ones while values that are greater than one will
/// give more importance to the scores returned by this query.
pub struct BoostQuery<C: Codec> {
    query: Box<dyn Query<C>>,
    boost: f64,
}

impl<C: Codec> BoostQuery<C> {
    pub fn build(query: Box<dyn Query<C>>, boost: f64) -> Box<dyn Query<C>> {
        if (boost - 1.0f64).abs() <= f64::EPSILON {
            query
        } else {
            Box::new(BoostQuery { query, boost })
        }
    }
}

impl<C: Codec> Query<C> for BoostQuery<C> {
    fn create_weight(
        &self,
        searcher: &dyn SearchPlanBuilder<C>,
        needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        let mut weight = self.query.create_weight(searcher, needs_scores)?;
        Weight::<C>::normalize(weight.as_mut(), 1.0f64, self.boost);
        // weight.normalize(1.0f32, self.boost);
        Ok(Box::new(BoostWeight::new(weight, self.boost)))
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        self.query.extract_terms()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl<C: Codec> fmt::Display for BoostQuery<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "BoostQuery(query: {}, boost: {})",
            &self.query, self.boost
        )
    }
}

struct BoostWeight<C: Codec> {
    weight: Box<dyn Weight<C>>,
    boost: f64,
}

impl<C: Codec> BoostWeight<C> {
    pub fn new(weight: Box<dyn Weight<C>>, boost: f64) -> BoostWeight<C> {
        assert!((boost - 1.0f64).abs() > f64::EPSILON);

        BoostWeight { weight, boost }
    }
}

impl<C: Codec> Weight<C> for BoostWeight<C> {
    fn create_scorer(
        &self,
        leaf_reader: &LeafReaderContext<'_, C>,
    ) -> Result<Option<Box<dyn Scorer>>> {
        self.weight.create_scorer(leaf_reader)
    }

    fn query_type(&self) -> &'static str {
        BOOST_QUERY
    }

    fn actual_query_type(&self) -> &'static str {
        self.weight.query_type()
    }

    fn normalize(&mut self, norm: f64, boost: f64) {
        self.weight.normalize(norm, boost * self.boost)
    }

    fn value_for_normalization(&self) -> f64 {
        self.weight.value_for_normalization()
    }

    fn needs_scores(&self) -> bool {
        self.weight.needs_scores()
    }

    fn explain(&self, reader: &LeafReaderContext<'_, C>, doc: DocId) -> Result<Explanation> {
        self.weight.explain(reader, doc)
    }
}

impl<C: Codec> fmt::Display for BoostWeight<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "BoostWeight(weight: {}, boost: {})",
            &self.weight, self.boost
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
    fn test_boost_query() {
        // create index directory
        let dir_name = "/tmp/boost_query";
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
            let boost_query = BoostQuery::build(Box::new(MatchAllDocsQuery), 2.0);
            println!("boost_query = {}", boost_query);

            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&*boost_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 3);

            let reader = writer.get_reader(true, false).unwrap();
            let boost_weight = boost_query.create_weight(&index_searcher, true).unwrap();
            println!("boost_weight = {}", boost_weight);
            for reader in reader.leaves() {
                let explanation = boost_weight.explain(&reader, 1).unwrap().to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = boost_weight.query_type();
            assert_eq!(query_type, "boost");
        }

        close_dir(dir_name).unwrap();
    }
}
