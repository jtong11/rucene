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

pub mod lucene54;

pub(crate) mod doc_values_format;

pub use self::doc_values_format::*;

mod doc_values_producer;

pub use self::doc_values_producer::*;

mod doc_values_consumer;

pub use self::doc_values_consumer::*;

mod doc_values_writer;

pub use self::doc_values_writer::*;

mod doc_values_iterator;

pub use self::doc_values_iterator::*;

use core::codec::doc_values::lucene54::DocValuesTermIterator;
use core::util::DocId;

use error::Result;
use std::cmp::Ordering;
use std::sync::Arc;

/// When returned by next_ord() it means there are no more ordinals for the document.
pub const NO_MORE_ORDS: i64 = -1;

pub trait BinaryDocValues: Send + Sync {
    fn get(&mut self, doc_id: DocId) -> Result<Vec<u8>>;
}

impl<T: BinaryDocValues + ?Sized> BinaryDocValues for Box<T> {
    fn get(&mut self, doc_id: DocId) -> Result<Vec<u8>> {
        (**self).get(doc_id)
    }
}

pub struct EmptyBinaryDocValues;

impl BinaryDocValues for EmptyBinaryDocValues {
    fn get(&mut self, _doc_id: DocId) -> Result<Vec<u8>> {
        Ok(Vec::with_capacity(0))
    }
}

/// A per-document numeric value.
pub trait NumericDocValues: Send + Sync {
    fn get(&self, doc_id: DocId) -> Result<i64>;

    fn get_mut(&mut self, doc_id: DocId) -> Result<i64> {
        self.get(doc_id)
    }
}

impl<T: NumericDocValues + ?Sized> NumericDocValues for Box<T> {
    fn get(&self, doc_id: DocId) -> Result<i64> {
        (**self).get(doc_id)
    }

    fn get_mut(&mut self, doc_id: DocId) -> Result<i64> {
        (**self).get_mut(doc_id)
    }
}

/// a `NumericDocValues` that always produce 0
#[derive(Default)]
pub struct EmptyNumericDocValues;

impl NumericDocValues for EmptyNumericDocValues {
    fn get(&self, _doc_id: DocId) -> Result<i64> {
        Ok(0)
    }
}

pub trait SortedNumericDocValues: Send + Sync {
    /// positions to the specified document
    fn set_document(&mut self, doc: DocId) -> Result<()>;
    /// Retrieve the value for the current document at the specified index.
    /// An index ranges from 0 to count() - 1.
    fn value_at(&mut self, index: usize) -> Result<i64>;

    /// value count for current doc
    fn count(&self) -> usize;

    fn get_numeric_doc_values(&self) -> Option<Box<dyn NumericDocValues>> {
        None
    }
}

pub struct EmptySortedNumericDocValues;

impl SortedNumericDocValues for EmptySortedNumericDocValues {
    fn set_document(&mut self, _doc: DocId) -> Result<()> {
        Ok(())
    }

    fn value_at(&mut self, _index: usize) -> Result<i64> {
        unreachable!()
    }

    fn count(&self) -> usize {
        0
    }
}

pub trait SortedDocValues: BinaryDocValues {
    fn get_ord(&mut self, doc_id: DocId) -> Result<i32>;

    fn lookup_ord(&mut self, ord: i32) -> Result<Vec<u8>>;

    fn value_count(&self) -> usize;

    /// if key exists, return its ordinal, else return
    /// - insertion_point - 1.
    fn lookup_term(&mut self, key: &[u8]) -> Result<i32> {
        let mut low = 0;
        let mut high = self.value_count() as i32 - 1;
        while low <= high {
            let mid = low + (high - low) / 2;
            let term = self.lookup_ord(mid)?;
            match term.as_slice().cmp(key) {
                Ordering::Less => {
                    low = mid + 1;
                }
                Ordering::Greater => {
                    high = mid - 1;
                }
                Ordering::Equal => {
                    return Ok(mid);
                }
            }
        }
        Ok(-(low + 1)) // key not found
    }

    fn term_iterator(&self) -> Result<DocValuesTermIterator>;
}

impl<T: SortedDocValues + ?Sized> SortedDocValues for Box<T> {
    fn get_ord(&mut self, doc_id: DocId) -> Result<i32> {
        (**self).get_ord(doc_id)
    }

    fn lookup_ord(&mut self, ord: i32) -> Result<Vec<u8>> {
        (**self).lookup_ord(ord)
    }

    fn value_count(&self) -> usize {
        (**self).value_count()
    }

    fn term_iterator(&self) -> Result<DocValuesTermIterator> {
        (**self).term_iterator()
    }
}

pub struct EmptySortedDocValues;

impl SortedDocValues for EmptySortedDocValues {
    fn get_ord(&mut self, _doc_id: DocId) -> Result<i32> {
        Ok(-1)
    }

    fn lookup_ord(&mut self, _ord: i32) -> Result<Vec<u8>> {
        Ok(Vec::with_capacity(0))
    }

    fn value_count(&self) -> usize {
        0
    }

    fn term_iterator(&self) -> Result<DocValuesTermIterator> {
        Ok(DocValuesTermIterator::empty())
    }
}

impl BinaryDocValues for EmptySortedDocValues {
    fn get(&mut self, _doc_id: DocId) -> Result<Vec<u8>> {
        Ok(Vec::with_capacity(0))
    }
}

pub trait SortedSetDocValues: Send + Sync {
    /// positions to the specified document
    fn set_document(&mut self, doc: DocId) -> Result<()>;

    /// Returns the next ordinal for the current document (previously
    /// set by `Self::set_document()`)
    fn next_ord(&mut self) -> Result<i64>;

    /// Retrieves the value for the specified ordinal.
    fn lookup_ord(&mut self, ord: i64) -> Result<Vec<u8>>;

    /// Returns the number of unique values.
    fn get_value_count(&self) -> usize;

    /// if `key` exists, returns its ordinal, else return `-insertion_point - 1`
    fn lookup_term(&mut self, key: &[u8]) -> Result<i64> {
        let mut low = 0_i64;
        let mut high = self.get_value_count() as i64 - 1;
        while low <= high {
            let mid = low + (high - low) / 2;
            let term = self.lookup_ord(mid)?;
            match term.as_slice().cmp(key) {
                Ordering::Less => {
                    low = mid + 1;
                }
                Ordering::Greater => {
                    high = mid - 1;
                }
                Ordering::Equal => {
                    return Ok(mid);
                }
            }
        }
        Ok(-(low + 1)) // key not found
    }

    /// return a `TermIterator` over the values
    fn term_iterator(&self) -> Result<DocValuesTermIterator>;
}

pub struct EmptySortedSetDocValues;

impl SortedSetDocValues for EmptySortedSetDocValues {
    fn set_document(&mut self, _doc: DocId) -> Result<()> {
        Ok(())
    }
    fn next_ord(&mut self) -> Result<i64> {
        Ok(NO_MORE_ORDS)
    }
    fn lookup_ord(&mut self, _ord: i64) -> Result<Vec<u8>> {
        Ok(Vec::with_capacity(0))
    }
    fn get_value_count(&self) -> usize {
        0
    }

    fn lookup_term(&mut self, _key: &[u8]) -> Result<i64> {
        Ok(-1)
    }

    fn term_iterator(&self) -> Result<DocValuesTermIterator> {
        Ok(DocValuesTermIterator::empty())
    }
}

pub enum DocValuesProviderEnum {
    Binary(Arc<dyn BinaryDocValuesProvider>),
    Numeric(Arc<dyn NumericDocValuesProvider>),
    Sorted(Arc<dyn SortedDocValuesProvider>),
    SortedNumeric(Arc<dyn SortedNumericDocValuesProvider>),
    SortedSet(Arc<dyn SortedSetDocValuesProvider>),
}

pub trait BinaryDocValuesProvider: Send + Sync {
    fn get(&self) -> Result<Box<dyn BinaryDocValues>>;
}

pub trait NumericDocValuesProvider: Send + Sync {
    fn get(&self) -> Result<Box<dyn NumericDocValues>>;
}

pub trait SortedNumericDocValuesProvider: Send + Sync {
    fn get(&self) -> Result<Box<dyn SortedNumericDocValues>>;
}

pub trait SortedDocValuesProvider: Send + Sync {
    fn get(&self) -> Result<Box<dyn SortedDocValues>>;
}

pub trait SortedSetDocValuesProvider: Send + Sync {
    fn get(&self) -> Result<Box<dyn SortedSetDocValues>>;
}

#[cfg(test)]
pub mod tests {
    use core::codec::doc_values::lucene54::{Lucene54DocValuesFormat, SparseLongValues};
    use core::codec::doc_values::NumericDocValues;
    use core::doc::{Fieldable, SortedNumericDocValuesField, SortedSetDocValuesField};
    use core::index::reader::IndexReader;
    use core::index::writer::default_index_writer;
    use core::store::directory::close_dir;
    use core::store::io::{DataInput, DataOutput, FSIndexOutput, MmapIndexInput};
    use core::util::{Bits, DocId, LongValues, SparseBits};
    use error::Result;
    use std::io::Write;
    use std::path::{Path, PathBuf};

    #[derive(Clone)]
    pub struct MockLongValues {
        values: Vec<i64>,
    }

    impl LongValues for MockLongValues {
        fn get64(&self, index: i64) -> Result<i64> {
            Ok(self.values[index as usize])
        }
    }

    impl NumericDocValues for MockLongValues {
        fn get(&self, doc_id: DocId) -> Result<i64> {
            Ok(self.values[doc_id as usize])
        }
    }

    #[test]
    fn test_sparse_long_values() {
        for _ in 0..5 {
            let num_docs: usize = rand::random::<u64>() as usize;
            let num_docs = num_docs % 100;
            let mut doc_ids: Vec<i64> = Vec::with_capacity(num_docs);
            let mut values: Vec<i64> = Vec::with_capacity(num_docs);
            let max_doc = if num_docs == 0 {
                let rand: u64 = rand::random();
                1 + (rand % 10) as i64
            } else {
                let rand: u64 = rand::random();
                doc_ids.push((rand % 10) as i64);
                for i in 1..num_docs {
                    let rand: u64 = rand::random();
                    doc_ids.push(doc_ids[i - 1] + 1 + (rand % 100) as i64);
                }
                doc_ids[num_docs - 1] + 1 + (rand % 10) as i64
            };
            for _ in 0..num_docs {
                let rand: u64 = rand::random();
                values.push((rand % 100) as i64);
            }

            let missing_value: i64 = rand::random();
            let live_bits = SparseBits::new(
                max_doc,
                num_docs as i64,
                MockLongValues {
                    values: doc_ids.clone(),
                },
            )
            .unwrap();
            // random-access
            for _ in 0..2000 {
                let doc_id: u32 = rand::random();
                let doc_id = doc_id % (max_doc as u32 - 1);
                let exists = live_bits.get(doc_id as usize).unwrap();
                assert_eq!(exists, doc_ids.binary_search(&(doc_id as i64)).is_ok());
            }
            // sequential access
            let mut doc_id = 0;
            loop {
                if doc_id >= max_doc {
                    break;
                }

                let exists = live_bits.get(doc_id as usize).unwrap();
                assert_eq!(exists, doc_ids.binary_search(&doc_id).is_ok());

                let rand: usize = rand::random::<u64>() as usize;
                doc_id += 1 + (rand % 3) as i64;
            }

            let sparse_values = SparseLongValues::new(
                live_bits,
                Box::new(MockLongValues {
                    values: values.clone(),
                }),
                missing_value,
            );

            // random-access
            for _ in 0..2000 {
                let doc_id: u32 = rand::random();
                let doc_id = (doc_id % (max_doc as u32 - 1)) as i32;
                let value = sparse_values.get(doc_id).unwrap();
                if let Ok(idx) = doc_ids.binary_search(&(doc_id as i64)) {
                    assert_eq!(values[idx], value);
                } else {
                    assert_eq!(missing_value, value);
                }
            }

            // sequential access
            let mut doc_id = 0;
            loop {
                if doc_id >= max_doc {
                    break;
                }

                let value = sparse_values.get(doc_id as i32).unwrap();
                if let Ok(idx) = doc_ids.binary_search(&doc_id) {
                    assert_eq!(values[idx], value);
                } else {
                    assert_eq!(missing_value, value);
                }

                let rand: usize = rand::random::<u64>() as usize;
                doc_id += 1 + (rand % 3) as i64;
            }
        }
    }

    #[test]
    fn test_sorted_set_around_block_size() {
        let frontier = 1 << Lucene54DocValuesFormat::DIRECT_MONOTONIC_BLOCK_SHIFT;
        let mut max_doc = frontier - 1;
        loop {
            if max_doc > frontier + 1 {
                break;
            }

            let dir_name = "/tmp/test_sorted_set_around_block_size";
            let (_directory, index_writer) = default_index_writer(dir_name);
            let temp_name = "/tmp/test_sorted_set_around_block_size.txt";
            let path: PathBuf = Path::new(temp_name).into();

            {
                let mut output = FSIndexOutput::new(temp_name.to_string(), &path).unwrap();

                for i in 0..max_doc {
                    let value0 = format!("v0-{}", i);
                    let value1 = format!("v1-{}", i);
                    let mut fields: Vec<Box<dyn Fieldable>> = vec![];
                    fields.push(Box::new(SortedSetDocValuesField::new(
                        "sset",
                        value0.as_bytes(),
                    )));
                    fields.push(Box::new(SortedSetDocValuesField::new(
                        "sset",
                        value1.as_bytes(),
                    )));

                    index_writer.add_document(fields).unwrap();

                    output.write_vint(2).unwrap();
                    for v in vec![value0, value1] {
                        output.write_vint(v.len() as i32).unwrap();
                        output
                            .write_bytes(v.as_bytes(), 0, v.as_bytes().len())
                            .unwrap();
                    }
                }

                index_writer.commit().unwrap();
                index_writer.force_merge(1, true).unwrap();
                output.flush().unwrap();
            }

            {
                let index_reader = index_writer.get_reader(true, true).unwrap();
                index_writer.close().unwrap();
                let leaves = index_reader.leaves();
                let leaf_reader = leaves.first().unwrap();
                assert_eq!(max_doc, leaf_reader.reader.max_doc());
                let mut values = leaf_reader
                    .reader
                    .get_sorted_set_doc_values("sset")
                    .unwrap();
                let mut input = MmapIndexInput::new(&path).unwrap();
                for i in 0..max_doc {
                    values.set_document(i).unwrap();

                    let num_values = input.read_vint().unwrap();
                    for _ in 0..num_values {
                        let length = input.read_vint().unwrap();
                        let mut value = vec![0u8; length as usize];
                        input.read_bytes(&mut value, 0, length as usize).unwrap();

                        let ord = values.next_ord().unwrap();
                        assert_eq!(values.lookup_ord(ord).unwrap(), value);
                    }
                }
            }

            ::std::fs::remove_file(temp_name).unwrap();
            close_dir(dir_name).unwrap();
            max_doc += 1;
        }
    }

    #[test]
    fn test_sorted_numeric_around_block_size() {
        let frontier = 1 << Lucene54DocValuesFormat::DIRECT_MONOTONIC_BLOCK_SHIFT;
        let mut max_doc = frontier - 1;
        loop {
            if max_doc > frontier + 1 {
                break;
            }

            let dir_name = "/tmp/test_sorted_numeric_around_block_size";
            let (_directory, index_writer) = default_index_writer(dir_name);
            let temp_name = "/tmp/test_sorted_numeric_around_block_size.txt";
            let path: PathBuf = Path::new(temp_name).into();

            {
                let mut output = FSIndexOutput::new(temp_name.to_string(), &path).unwrap();

                for _ in 0..max_doc {
                    let rand: u32 = rand::random();
                    let value0 = rand % 100;
                    let rand: u32 = rand::random();
                    let value1 = rand % 100;
                    let mut fields: Vec<Box<dyn Fieldable>> = vec![];
                    fields.push(Box::new(SortedNumericDocValuesField::new(
                        "snum",
                        value0 as i64,
                    )));
                    fields.push(Box::new(SortedNumericDocValuesField::new(
                        "snum",
                        value1 as i64,
                    )));

                    index_writer.add_document(fields).unwrap();

                    let min = value0.min(value1);
                    let max = value0.max(value1);
                    output.write_vlong(min as i64).unwrap();
                    output.write_vlong(max as i64).unwrap();
                }

                index_writer.commit().unwrap();
                index_writer.force_merge(1, true).unwrap();
                output.flush().unwrap();
            }

            {
                let index_reader = index_writer.get_reader(true, true).unwrap();
                index_writer.close().unwrap();
                let leaves = index_reader.leaves();
                let leaf_reader = leaves.first().unwrap();
                assert_eq!(max_doc, leaf_reader.reader.max_doc());
                let mut values = leaf_reader
                    .reader
                    .get_sorted_numeric_doc_values("snum")
                    .unwrap();
                let mut input = MmapIndexInput::new(&path).unwrap();
                for i in 0..max_doc {
                    values.set_document(i).unwrap();
                    assert_eq!(2, values.count());

                    assert_eq!(input.read_vlong().unwrap(), values.value_at(0).unwrap());
                    assert_eq!(input.read_vlong().unwrap(), values.value_at(1).unwrap());
                }
            }

            ::std::fs::remove_file(temp_name).unwrap();
            close_dir(dir_name).unwrap();
            max_doc += 1;
        }
    }
}
