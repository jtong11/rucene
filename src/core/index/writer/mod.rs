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

mod index_writer;

pub use self::index_writer::*;

mod bufferd_updates;

pub use self::bufferd_updates::*;

mod delete_policy;

pub use self::delete_policy::*;

mod dir_wrapper;

pub use self::dir_wrapper::*;

mod doc_consumer;

pub use self::doc_consumer::*;

mod doc_writer;

pub use self::doc_writer::*;

mod doc_writer_delete_queue;

pub use self::doc_writer_delete_queue::*;

mod doc_writer_flush_queue;

pub use self::doc_writer_flush_queue::*;

mod flush_control;

pub use self::flush_control::*;

mod flush_policy;

pub use self::flush_policy::*;

mod index_file_deleter;

pub use self::index_file_deleter::*;

mod index_writer_config;

pub use self::index_writer_config::*;

mod doc_writer_per_thread;

pub use self::doc_writer_per_thread::*;

mod prefix_code_terms;

pub use self::prefix_code_terms::*;

pub mod doc_values_update;

pub use self::doc_values_update::*;
use core::codec::CodecEnum;
use core::index::merge::{SerialMergeScheduler, TieredMergePolicy};
use core::store::directory::{open_dir, FSDirectory};
use std::sync::Arc;

pub fn default_index_writer(
    dir_name: &str,
) -> (
    Arc<FSDirectory>,
    IndexWriter<FSDirectory, CodecEnum, SerialMergeScheduler, TieredMergePolicy>,
) {
    // create index writer
    let directory = Arc::new(open_dir(dir_name).unwrap());
    let config = IndexWriterConfig::default();
    let index_writer = IndexWriter::new(directory.clone(), Arc::new(config)).unwrap();

    (directory, index_writer)
}

#[cfg(test)]
mod tests {
    use core::codec::{Codec, Lucene62Codec};
    use core::doc::{
        BinaryDocValuesField, Fieldable, IndexOptions, NumericDocValuesField,
        SortedNumericDocValuesField, SortedSetDocValuesField, Term,
    };
    use core::index::merge::{ConcurrentMergeScheduler, TieredMergePolicy};
    use core::index::reader::{IndexReader, StandardDirectoryReader};
    use core::index::writer::default_index_writer;
    use core::search::collector::TopDocsCollector;
    use core::search::query::TermQuery;
    use core::search::{
        DefaultIndexSearcher, DefaultSimilarityProducer, IndexSearcher, ReferenceManager,
        RefreshListener, SearcherFactory, SearcherManager,
    };
    use core::store::directory::{close_dir, FSDirectory};
    use error::Result;
    use rand::random;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Arc;

    #[test]
    fn test_many_reopens_and_fields() {
        let dir_name = "/tmp/test_many_reopens_and_fields";
        let (directory, index_writer) = default_index_writer(dir_name);

        let num_fields = 7usize;
        let num_dv_fields = 3usize;
        let mut field_values = vec![1i64; num_fields];

        let num_rounds = 5;
        let mut doc_id = 0;
        for _ in 0..num_rounds {
            let num_docs = 5;

            for _ in 0..num_docs {
                let mut fields: Vec<Box<dyn Fieldable>> = vec![];
                let mut id_field =
                    BinaryDocValuesField::new("id", format!("doc-{}", doc_id).as_bytes());
                let mut key_field = BinaryDocValuesField::new("key", "all".as_bytes());

                id_field.field.field_type.index_options = IndexOptions::Docs;
                key_field.field.field_type.index_options = IndexOptions::Docs;

                fields.push(Box::new(id_field));
                fields.push(Box::new(key_field));
                // add all fields with their current value
                for f in 0..field_values.len() {
                    if f < num_dv_fields {
                        fields.push(Box::new(SortedNumericDocValuesField::new(
                            &format!("f{}", f),
                            field_values[f],
                        )));
                    } else {
                        fields.push(Box::new(BinaryDocValuesField::new(
                            &format!("f{}", f),
                            &field_values[f].to_ne_bytes(),
                        )));
                    }
                }
                index_writer.add_document(fields).unwrap();
                doc_id += 1;
            }

            let field_idx: usize = rand::random::<u64>() as usize;
            let field_idx = field_idx % field_values.len();
            let update_field = format!("f{}", field_idx);
            if field_idx < num_dv_fields {
                field_values[field_idx] += 1;
                index_writer
                    .update_numeric_doc_value(
                        Term::new("key".to_string(), "all".as_bytes().to_vec()),
                        &update_field,
                        field_values[field_idx],
                    )
                    .unwrap();
            }

            let rate: f32 = random();
            if rate < 0.2 {
                let delete_doc: i32 = random();
                let delete_doc = delete_doc % doc_id;
                index_writer
                    .delete_documents_by_terms(vec![Term::new(
                        "id".to_string(),
                        format!("doc-{}", delete_doc).into_bytes(),
                    )])
                    .unwrap();
            }

            let is_nrt: bool = rand::random();
            let index_reader = if is_nrt {
                index_writer.get_reader(true, false).unwrap()
            } else {
                index_writer.commit().unwrap();
                StandardDirectoryReader::open(directory.clone()).unwrap()
            };

            assert!(index_reader.num_docs() > 0);
            for leaf in index_reader.leaves() {
                let r = leaf.reader;
                let live_docs = r.live_docs();

                for field in 0..field_values.len() {
                    let f = format!("f{}", field);
                    let mut bdv = r.get_binary_doc_values(&f);
                    let mut ndv = r.get_sorted_numeric_doc_values(&f);

                    if field < num_dv_fields {
                        assert!(ndv.is_ok());
                        assert!(bdv.is_err());
                    } else {
                        assert!(ndv.is_err());
                        assert!(bdv.is_ok());
                    }

                    let mut docs_with_field = r.get_docs_with_field(&f).unwrap();
                    for doc in 0..r.max_doc() {
                        if live_docs.get(doc as usize).unwrap() {
                            assert!(docs_with_field.get(doc as usize).unwrap());

                            if field < num_dv_fields {
                                let ndv = ndv.as_mut().unwrap();
                                ndv.set_document(doc).unwrap();
                                let value = ndv.value_at(0).unwrap();

                                assert_eq!(
                                    field_values[field], value,
                                    "invalid numeric value for doc={}, field={}",
                                    doc, f,
                                );
                            } else {
                                let value = bdv.as_mut().unwrap().get(doc).unwrap();
                                let mut slice = [0u8; 8];
                                if value.len() >= 8 {
                                    slice.copy_from_slice(&value[..8]);
                                }
                                assert_eq!(
                                    field_values[field],
                                    i64::from_ne_bytes(slice),
                                    "invalid binary value for doc={}, field={}",
                                    doc,
                                    f
                                );
                            }
                        }
                    }
                }
            }
        }

        index_writer.close().unwrap();
        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_update_diff_docs_in_diff_gens() {
        let dir_name = "/tmp/test_update_diff_docs_in_diff_gens";
        let (_directory, index_writer) = default_index_writer(dir_name);

        let num_docs = 100;
        for i in 0..num_docs {
            let mut fields: Vec<Box<dyn Fieldable>> = vec![];
            let mut id_field = BinaryDocValuesField::new("id", format!("doc-{}", i).as_bytes());
            id_field.field.field_type.index_options = IndexOptions::Docs;
            fields.push(Box::new(id_field));

            let value: i64 = random();
            let value = value % 1_000_000;
            fields.push(Box::new(SortedNumericDocValuesField::new("cf", value)));
            fields.push(Box::new(BinaryDocValuesField::new(
                "f",
                &value.to_ne_bytes(),
            )));

            index_writer.add_document(fields).unwrap();
        }

        let num_gens = 5;
        for _ in 0..num_gens {
            let doc: i32 = random();
            let doc = doc % num_docs;

            let term = Term::new("id".to_string(), format!("doc-{}", doc).into_bytes());
            index_writer
                .update_numeric_doc_value(term, "cf", 1_111_111)
                .unwrap();

            let index_reader = index_writer.get_reader(true, false).unwrap();
            for leaf in index_reader.leaves() {
                let r = leaf.reader;
                let mut fbdv = r.get_binary_doc_values("f").unwrap();
                let mut cfndv = r.get_sorted_numeric_doc_values("cf").unwrap();

                for j in 0..r.max_doc() {
                    cfndv.set_document(j).unwrap();
                    let v1 = cfndv.value_at(0).unwrap();
                    if v1 != 1_111_111 {
                        let v2 = fbdv.get(j).unwrap();
                        let mut slice = [0u8; 8];
                        if v2.len() >= 8 {
                            slice.copy_from_slice(&v2[..8]);
                        }
                        assert_eq!(v1, i64::from_ne_bytes(slice));
                    }
                }
            }
        }

        index_writer.close().unwrap();
        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_stress_multi_threading() {
        let dir_name = "/tmp/test_stress_multi_threading";
        let (directory, index_writer) = default_index_writer(dir_name);

        let num_fields = 3;
        let num_docs = 2000;
        for i in 0..num_docs {
            let mut fields: Vec<Box<dyn Fieldable>> = vec![];
            let mut id_field = BinaryDocValuesField::new("id", format!("doc-{}", i).as_bytes());
            id_field.field.field_type.index_options = IndexOptions::Docs;
            fields.push(Box::new(id_field));

            let group: f32 = random();
            let g = if group < 0.1 {
                "g0"
            } else if group < 0.5 {
                "g1"
            } else if group < 0.8 {
                "g2"
            } else {
                "g3"
            };
            let mut g_field = BinaryDocValuesField::new("upd_key", g.as_bytes());
            g_field.field.field_type.index_options = IndexOptions::Docs;
            fields.push(Box::new(g_field));

            for j in 0..num_fields {
                let value: i64 = random();
                let value = value % 1_000_000;
                fields.push(Box::new(NumericDocValuesField::new(
                    &format!("cf{}", j),
                    value,
                )));
                fields.push(Box::new(BinaryDocValuesField::new(
                    &format!("f{}", j),
                    &value.to_ne_bytes(),
                )));
            }

            index_writer.add_document(fields).unwrap();
        }

        index_writer.commit().unwrap();

        let index_writer = Arc::new(index_writer);
        let num_threads = 5;
        let num_updates = Arc::new(AtomicI32::new(100));
        let mut threads = vec![];
        for i in 0..num_threads {
            let index_writer = index_writer.clone();
            let num_updates = num_updates.clone();

            let handler = std::thread::Builder::new()
                .name(format!("update_thread-{}", i))
                .spawn(move || {
                    let mut _index_reader = index_writer.get_reader(true, false).unwrap();

                    loop {
                        let old = num_updates.fetch_sub(1, Ordering::AcqRel);
                        if old <= 0 {
                            break;
                        }

                        let group: f32 = random();
                        let g = if group < 0.1 {
                            "g0"
                        } else if group < 0.5 {
                            "g1"
                        } else if group < 0.8 {
                            "g2"
                        } else {
                            "g3"
                        };

                        let term = Term::new("upd_key".to_string(), g.as_bytes().to_vec());
                        let field: u32 = random();
                        let field = field % num_fields;
                        let cf = format!("cf{}", field);

                        index_writer
                            .update_numeric_doc_value(term, &cf, 1_111_111)
                            .unwrap();

                        let rate: f32 = random();
                        if rate < 0.2 {
                            let delete_doc: i32 = random();
                            let delete_doc = delete_doc % num_docs;
                            index_writer
                                .delete_documents_by_terms(vec![Term::new(
                                    "id".to_string(),
                                    format!("doc-{}", delete_doc).into_bytes(),
                                )])
                                .unwrap();
                        }

                        let rate: f32 = random();
                        if rate < 0.05 {
                            index_writer.commit().unwrap();
                        }

                        let rate: f32 = random();
                        if rate < 0.1 {
                            _index_reader = index_writer.get_reader(true, false).unwrap();
                        }
                    }
                });

            threads.push(handler.unwrap());
        }

        for t in threads {
            t.join().unwrap();
        }

        index_writer.close().unwrap();
        let index_reader = StandardDirectoryReader::<
            FSDirectory,
            Lucene62Codec,
            ConcurrentMergeScheduler,
            TieredMergePolicy,
        >::open(directory.clone())
        .unwrap();
        for leaf in index_reader.leaves() {
            let r = leaf.reader;
            for i in 0..num_fields {
                let f = format!("f{}", i);
                let cf = format!("cf{}", i);

                let mut bdv = r.get_binary_doc_values(&f).unwrap();
                let ndv = r.get_numeric_doc_values(&cf).unwrap();

                let mut docs_with_bdv = r.get_docs_with_field(&f).unwrap();
                let mut docs_with_ndv = r.get_docs_with_field(&cf).unwrap();
                let live_docs = r.live_docs();

                for j in 0..r.max_doc() as usize {
                    if live_docs.get(j).unwrap() {
                        assert_eq!(docs_with_bdv.get(j).unwrap(), true);
                        assert_eq!(docs_with_ndv.get(j).unwrap(), true);

                        let v1 = ndv.get(0).unwrap();
                        if v1 != 1_111_111 {
                            let v2 = bdv.get(j as i32).unwrap();
                            let mut slice = [0u8; 8];
                            if v2.len() >= 8 {
                                slice.copy_from_slice(&v2[..8]);
                            }
                            assert_eq!(v1, i64::from_ne_bytes(slice));
                        }
                    }
                }
            }
        }

        close_dir(dir_name).unwrap();
    }

    #[test]
    fn test_2b_doc_values() {
        let dir_name = "/tmp/test_2b_doc_values";
        let (directory, index_writer) = default_index_writer(dir_name);

        let num_docs = 1_000_000i32;
        for i in 0..num_docs {
            let mut fields: Vec<Box<dyn Fieldable>> = vec![];
            let value = vec![(i >> 24) as u8, (i >> 16) as u8, (i >> 8) as u8, i as u8];

            fields.push(Box::new(BinaryDocValuesField::new("bdv", value.as_slice())));
            fields.push(Box::new(NumericDocValuesField::new("ndv", i as i64)));
            fields.push(Box::new(SortedSetDocValuesField::new(
                "sdv",
                value.as_slice(),
            )));

            index_writer.add_document(fields).unwrap();
        }

        index_writer.commit().unwrap();
        index_writer.close().unwrap();

        let index_reader = StandardDirectoryReader::<
            FSDirectory,
            Lucene62Codec,
            ConcurrentMergeScheduler,
            TieredMergePolicy,
        >::open(directory.clone())
        .unwrap();

        let mut expected_value = 0;
        for leaf in index_reader.leaves() {
            let r = leaf.reader;
            let mut bdv = r.get_binary_doc_values("bdv").unwrap();
            let ndv = r.get_numeric_doc_values("ndv").unwrap();
            let mut sdv = r.get_sorted_set_doc_values("sdv").unwrap();

            for i in 0..r.max_doc() {
                let v = vec![
                    (expected_value >> 24) as u8,
                    (expected_value >> 16) as u8,
                    (expected_value >> 8) as u8,
                    expected_value as u8,
                ];

                assert_eq!(v, bdv.get(i).unwrap());
                assert_eq!(expected_value as i64, ndv.get(i).unwrap());

                sdv.set_document(i).unwrap();
                let ord = sdv.next_ord().unwrap();
                assert_eq!(v, sdv.lookup_ord(ord).unwrap());
                expected_value += 1;
            }
        }

        close_dir(dir_name).unwrap();
    }

    struct MockSearchFactory {}

    impl<C: Codec> SearcherFactory<C> for MockSearchFactory {
        type Searcher = DefaultIndexSearcher<
            C,
            dyn IndexReader<Codec = C>,
            Arc<dyn IndexReader<Codec = C>>,
            DefaultSimilarityProducer,
        >;

        fn new_searcher(&self, reader: Arc<dyn IndexReader<Codec = C>>) -> Result<Self::Searcher> {
            Ok(DefaultIndexSearcher::new(reader))
        }
    }

    pub struct MockLiveVersionMap {}

    impl MockLiveVersionMap {
        #[allow(dead_code)]
        pub fn new() -> Self {
            Self {}
        }

        fn before_refresh(&self) {}

        fn after_refresh(&self) {}
    }

    impl RefreshListener for MockLiveVersionMap {
        fn before_refresh(&self) -> Result<()> {
            self.before_refresh();
            Ok(())
        }

        fn after_refresh(&self, _refreshed: bool) -> Result<()> {
            self.after_refresh();
            Ok(())
        }
    }

    #[test]
    fn test_try_delete_document() {
        let dir_name = "/tmp/test_try_delete_document";
        let (directory, index_writer) = default_index_writer(dir_name);
        for i in 0..10 {
            let mut fields: Vec<Box<dyn Fieldable>> = vec![];
            let mut field = BinaryDocValuesField::new("foo", format!("{}", i).as_bytes());
            field.field.field_type.index_options = IndexOptions::Docs;
            fields.push(Box::new(field));

            index_writer.add_document(fields).unwrap();
        }
        index_writer.commit().unwrap();

        let index_reader = StandardDirectoryReader::<
            FSDirectory,
            Lucene62Codec,
            ConcurrentMergeScheduler,
            TieredMergePolicy,
        >::open(directory.clone())
        .unwrap();
        let mgr: SearcherManager<Lucene62Codec, Arc<MockLiveVersionMap>, MockSearchFactory> =
            SearcherManager::new(Some(index_reader), MockSearchFactory {}, None).unwrap();
        let searcher = mgr.acquire().unwrap();

        let query = TermQuery::new(
            Term::new("foo".to_string(), "0".as_bytes().to_vec()),
            1.0f64,
            None,
        );
        let mut collector = TopDocsCollector::new(100);
        searcher.search(&query, &mut collector).unwrap();
        assert_eq!(1, collector.top_docs().total_hits());

        let result = index_writer
            .delete_documents_by_terms(vec![Term::new("foo".to_string(), "0".as_bytes().to_vec())])
            .unwrap();
        assert_ne!(0, result);
        assert!(index_writer.has_uncommitted_changes());

        index_writer.commit().unwrap();
        assert!(!index_writer.has_uncommitted_changes());

        let _ret = mgr.maybe_refresh().unwrap();
        let searcher = mgr.acquire().unwrap();
        let mut collector = TopDocsCollector::new(100);
        searcher.search(&query, &mut collector).unwrap();
        assert_eq!(0, collector.top_docs().total_hits());

        index_writer.close().unwrap();

        let index_reader = StandardDirectoryReader::<
            FSDirectory,
            Lucene62Codec,
            ConcurrentMergeScheduler,
            TieredMergePolicy,
        >::open(directory.clone())
        .unwrap();
        let mgr: SearcherManager<Lucene62Codec, Arc<MockLiveVersionMap>, MockSearchFactory> =
            SearcherManager::new(Some(index_reader), MockSearchFactory {}, None).unwrap();
        let searcher = mgr.acquire().unwrap();
        let mut collector = TopDocsCollector::new(100);
        searcher.search(&query, &mut collector).unwrap();
        assert_eq!(0, collector.top_docs().total_hits());

        close_dir(dir_name).unwrap();
    }
}
