use std::any::Any;
use std::fmt;

use core::codec::Codec;
use core::index::reader::LeafReaderContext;
use core::search::explanation::Explanation;
use core::search::query::{Query, TermQuery, Weight};
use core::search::scorer::BoostingScorer;
use core::search::scorer::Scorer;
use core::search::searcher::SearchPlanBuilder;
use core::util::DocId;
use error::Result;

const BOOSTING_QUERY: &str = "boosting";

pub struct BoostingQuery<C: Codec> {
    positive: Box<dyn Query<C>>,
    negative: Box<dyn Query<C>>,
    negative_boost: f64,
}

impl<C: Codec> BoostingQuery<C> {
    pub fn build(
        positive: Box<dyn Query<C>>,
        negative: Box<dyn Query<C>>,
        negative_boost: f64,
    ) -> Box<dyn Query<C>> {
        Box::new(BoostingQuery {
            positive,
            negative,
            negative_boost,
        })
    }
}

impl<C: Codec> Query<C> for BoostingQuery<C> {
    fn create_weight(
        &self,
        searcher: &dyn SearchPlanBuilder<C>,
        needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        Ok(Box::new(BoostingWeight::new(
            self.positive.create_weight(searcher, needs_scores)?,
            self.negative.create_weight(searcher, false)?,
            self.negative_boost,
        )))
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        self.positive.extract_terms()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl<C: Codec> fmt::Display for BoostingQuery<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "BoostingQuery(positive: {}, negative: {}, negative_boost: {})",
            &self.positive, &self.negative, self.negative_boost
        )
    }
}

struct BoostingWeight<C: Codec> {
    positive_weight: Box<dyn Weight<C>>,
    negative_weight: Box<dyn Weight<C>>,
    negative_boost: f64,
}

impl<C: Codec> BoostingWeight<C> {
    pub fn new(
        positive_weight: Box<dyn Weight<C>>,
        negative_weight: Box<dyn Weight<C>>,
        negative_boost: f64,
    ) -> BoostingWeight<C> {
        BoostingWeight {
            positive_weight,
            negative_weight,
            negative_boost,
        }
    }
}

impl<C: Codec> Weight<C> for BoostingWeight<C> {
    fn create_scorer(
        &self,
        leaf_reader: &LeafReaderContext<'_, C>,
    ) -> Result<Option<Box<dyn Scorer>>> {
        if let (Some(positive_scorer), Some(negative_scorer)) = (
            self.positive_weight.create_scorer(leaf_reader)?,
            self.negative_weight.create_scorer(leaf_reader)?,
        ) {
            Ok(Some(Box::new(BoostingScorer::new(
                positive_scorer,
                negative_scorer,
                self.negative_boost,
            ))))
        } else {
            Ok(None)
        }
    }

    fn query_type(&self) -> &'static str {
        BOOSTING_QUERY
    }

    fn actual_query_type(&self) -> &'static str {
        BOOSTING_QUERY
    }

    fn normalize(&mut self, norm: f64, boost: f64) {
        self.positive_weight.normalize(norm, boost)
    }

    fn value_for_normalization(&self) -> f64 {
        self.positive_weight.value_for_normalization()
    }

    fn needs_scores(&self) -> bool {
        self.positive_weight.needs_scores()
    }

    fn explain(&self, reader: &LeafReaderContext<'_, C>, doc: DocId) -> Result<Explanation> {
        self.positive_weight.explain(reader, doc)
    }
}

impl<C: Codec> fmt::Display for BoostingWeight<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "BoostingWeight(positive: {}, negative: {}, negative_boost: {})",
            &self.positive_weight, &self.negative_weight, self.negative_boost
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
    fn test_boosting_query() {
        // create index directory
        let dir_name = "/tmp/boosting_query";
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
                Term::new("title".into(), "dog".as_bytes().to_vec()),
                1.0,
                None,
            );
            let term_query_positive: TermQuery = TermQuery::new(
                Term::new("title".into(), "dog".as_bytes().to_vec()),
                1.0,
                None,
            );
            let term_query_negative: TermQuery = TermQuery::new(
                Term::new("title".into(), "dog".as_bytes().to_vec()),
                1.0,
                None,
            );
            let negative_boost: f64 = 0.5;
            let boosting_query = BoostingQuery::build(
                Box::new(term_query_positive),
                Box::new(term_query_negative),
                negative_boost,
            );

            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&*boosting_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);

            let mut collector1 = TopDocsCollector::new(10);
            index_searcher.search(&term_query, &mut collector1).unwrap();
            let top_docs1 = collector1.top_docs();
            assert_eq!(top_docs.total_hits(), 2);

            assert_eq!(
                top_docs.score_docs()[0].score(),
                top_docs1.score_docs()[0].score() * 0.5
            );
            assert_eq!(
                top_docs.score_docs()[1].score(),
                top_docs1.score_docs()[1].score() * 0.5
            );

            let reader = writer.get_reader(true, false).unwrap();
            let boosting_weight = boosting_query.create_weight(&index_searcher, true).unwrap();
            println!("term_weight = {}", boosting_weight);
            for reader in reader.leaves() {
                let explanation = boosting_weight.explain(&reader, 1).unwrap().to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = boosting_weight.query_type();
            assert_eq!(query_type, "boosting");
            let needs_scores = boosting_weight.needs_scores();
            assert_eq!(needs_scores, true);
        }

        close_dir(dir_name).unwrap();
    }
}
