use std::any::Any;
use std::fmt;

use core::codec::doc_values::DocValuesIterator;
use core::codec::Codec;
use core::index::reader::LeafReaderContext;
use core::search::explanation::Explanation;
use core::search::query::{Query, TermQuery, Weight};
use core::search::scorer::ConstantScoreScorer;
use core::search::scorer::Scorer;
use core::search::searcher::SearchPlanBuilder;
use core::util::DocId;
use error::Result;

const EXISTS_QUERY: &str = "exists";

pub struct ExistsQuery {
    field: String,
}

impl ExistsQuery {
    pub fn build(field: String) -> ExistsQuery {
        ExistsQuery { field }
    }
}

impl<C: Codec> Query<C> for ExistsQuery {
    fn create_weight(
        &self,
        _searcher: &dyn SearchPlanBuilder<C>,
        _needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        Ok(Box::new(ExistsWeight::new(self.field.clone())))
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        vec![]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl fmt::Display for ExistsQuery {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "ExistsQuery(field={})", &self.field)
    }
}

struct ExistsWeight {
    field: String,
    weight: f64,
    norm: f64,
}

impl ExistsWeight {
    pub fn new(field: String) -> ExistsWeight {
        ExistsWeight {
            field,
            weight: 0f64,
            norm: 0f64,
        }
    }
}

impl<C: Codec> Weight<C> for ExistsWeight {
    fn create_scorer(
        &self,
        leaf_reader: &LeafReaderContext<'_, C>,
    ) -> Result<Option<Box<dyn Scorer>>> {
        if let Some(field_info) = leaf_reader.reader.field_info(self.field.as_str()) {
            let cost: i32 = leaf_reader.reader.max_doc();
            let doc_iterator = DocValuesIterator::new(field_info.name.as_str(), cost, leaf_reader);

            return Ok(Some(Box::new(ConstantScoreScorer::new(
                self.weight,
                doc_iterator,
                cost as usize,
            ))));
        }

        Ok(None)
    }

    fn query_type(&self) -> &'static str {
        EXISTS_QUERY
    }

    fn actual_query_type(&self) -> &'static str {
        EXISTS_QUERY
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
            vec![Explanation::new(
                true,
                self.weight,
                "exists".to_string(),
                vec![],
            )],
        ))
    }
}

impl fmt::Display for ExistsWeight {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "ExistsWeight(field={}, weight={}, norm={})",
            &self.field, self.weight, self.norm
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use core::doc::{Fieldable, SortedNumericDocValuesField};
    use core::index::writer::{IndexWriter, IndexWriterConfig};
    use core::search::collector::TopDocsCollector;
    use core::search::{DefaultIndexSearcher, IndexSearcher};
    use core::store::directory::{close_dir, open_dir};

    use core::index::reader::IndexReader;
    use core::util::double2sortable_long;
    use std::sync::Arc;

    #[test]
    fn test_exists_query() {
        // create index directory
        let dir_name = "/tmp/exists_query";
        let directory = Arc::new(open_dir(dir_name).unwrap());
        // create index writer
        let config = Arc::new(IndexWriterConfig::default());
        let writer = IndexWriter::new(directory, config).unwrap();

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let v: f64 = 1.0;
            // let bytes = IntPoint::pack(&nums);
            doc.push(Box::new(SortedNumericDocValuesField::new(
                "age",
                double2sortable_long(v),
            )));
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let v: f64 = 1.0;
            // let bytes = IntPoint::pack(&nums);
            doc.push(Box::new(SortedNumericDocValuesField::new(
                "age",
                double2sortable_long(v),
            )));
            writer.add_document(doc).unwrap();
        }

        {
            let mut doc: Vec<Box<dyn Fieldable>> = vec![];
            // add indexed text field
            let v: f64 = 1.0;
            // let bytes = IntPoint::pack(&nums);
            doc.push(Box::new(SortedNumericDocValuesField::new(
                "title",
                double2sortable_long(v),
            )));
            writer.add_document(doc).unwrap();
        }

        // flush to disk
        writer.commit().unwrap();
        // new index search
        let reader = writer.get_reader(true, false).unwrap();
        let index_searcher = DefaultIndexSearcher::new(Arc::new(reader));

        {
            let exists_query = ExistsQuery::build("age".into());
            println!("exists_query = {}", exists_query);

            let mut collector = TopDocsCollector::new(10);
            index_searcher
                .search(&exists_query, &mut collector)
                .unwrap();
            let top_docs = collector.top_docs();
            assert_eq!(top_docs.total_hits(), 2);

            let reader = writer.get_reader(true, false).unwrap();
            let exists_weight = exists_query.create_weight(&index_searcher, true).unwrap();
            println!("exists_weight = {}", exists_weight);
            for reader in reader.leaves() {
                let explanation = exists_weight.explain(&reader, 0).unwrap().to_string(1);
                println!("explanation = {}", explanation);
            }

            let query_type = exists_weight.query_type();
            assert_eq!(query_type, "exists");
            let needs_scores = exists_weight.needs_scores();
            assert_eq!(needs_scores, false);
        }

        close_dir(dir_name).unwrap();
    }
}
