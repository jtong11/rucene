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

use core::search::collector::Collector;
use core::search::scorer::Scorer;
use core::search::NO_MORE_DOCS;
use core::util::DocId;
use core::util::{Bits, FixedBitSet};
use error::Result;
use std::sync::Arc;

/// used to score a range of documents at once.
/// Only queries that have a more optimized means of scoring
/// across a range of documents need to override this.
/// Otherwise, a default implementation is wrapped around
/// the `Scorer` returned by `Weight#create_scorer`.
pub struct BulkScorer<'a, S: Scorer + ?Sized + 'a> {
    scorer: &'a mut S,
}

impl<'a, S: Scorer + ?Sized + 'a> BulkScorer<'a, S> {
    pub fn new(scorer: &'a mut S) -> BulkScorer<'a, S> {
        BulkScorer { scorer }
    }

    pub fn scorer(&self) -> &S {
        self.scorer
    }

    pub fn score_fixed<T: Collector>(
        &mut self,
        collector: &mut T,
        accept_docs: Option<Arc<FixedBitSet>>,
        min: DocId,
        max: DocId,
    ) -> Result<DocId> {
        let min = if min < 0 { 0 } else { min };
        let max = if max < min { NO_MORE_DOCS } else { max };

        let mut current_doc = self.scorer.doc_id();
        if current_doc < min {
            current_doc = self.scorer.advance(min);
        }

        if let Some(bits) = accept_docs {
            while current_doc < max {
                if bits.get(current_doc as usize)? {
                    if collector.collect_terminate(current_doc, self.scorer) {
                        break;
                    }
                }
                current_doc = self.scorer.next();
            }
        } else {
            while current_doc < max {
                if collector.collect_terminate(current_doc, self.scorer) {
                    break;
                }
                current_doc = self.scorer.next();
            }
        }

        Ok(current_doc)
    }

    /// Collects matching documents in a range and return an estimation of the
    /// next matching document which is on or after `max`.
    ///
    /// *Arguments*
    ///     * `min` Score starting at, including, this document.
    ///     * `max` Score up to, but not including, this doc.
    ///
    /// The return value must be:
    ///     * >= `max`
    ///     * `DocIterator::NO_MORE_DOCS` if there are no more matches
    ///     * <= the first matching document that is >= `max` otherwise.
    ///
    /// `min` is the minimum document to be considered for matching. All
    /// documents strictly before this value must be ignored.
    ///
    /// Although `max` would be a legal return value for this method, higher
    /// values might help callers skip more efficiently over non-matching portions
    /// of the docID space.
    pub fn score<T: Collector, B: Bits + ?Sized>(
        &mut self,
        collector: &mut T,
        accept_docs: Option<&B>,
        min: DocId,
        max: DocId,
    ) -> Result<DocId> {
        let min = if min < 0 { 0 } else { min };
        let max = if max < min { NO_MORE_DOCS } else { max };

        self.score_range(collector, accept_docs, min, max)
    }

    fn score_range<T: Collector, B: Bits + ?Sized>(
        &mut self,
        collector: &mut T,
        accept_docs: Option<&B>,
        min: DocId,
        max: DocId,
    ) -> Result<DocId> {
        if let Some(bits) = accept_docs {
            self.score_range_in_docs_set(collector, bits, min, max)
        } else {
            self.score_range_all(collector, min, max)
        }
    }

    fn score_range_in_docs_set<T: Collector, B: Bits + ?Sized>(
        &mut self,
        collector: &mut T,
        accept_docs: &B,
        min: DocId,
        max: DocId,
    ) -> Result<DocId> {
        let mut current_doc = self.scorer.doc_id();

        if current_doc < min {
            current_doc = self.scorer.advance(min);
        }

        while current_doc < max {
            if accept_docs.get(current_doc as usize)? {
                if collector.collect_terminate(current_doc, self.scorer) {
                    break;
                }
            }
            current_doc = self.scorer.next();
        }

        Ok(current_doc)
    }

    fn score_range_all<T: Collector>(
        &mut self,
        collector: &mut T,
        min: DocId,
        max: DocId,
    ) -> Result<DocId> {
        let mut current_doc = self.scorer.doc_id();

        if current_doc < min {
            current_doc = self.scorer.advance(min);
        }

        while current_doc < max {
            if collector.collect_terminate(current_doc, self.scorer) {
                break;
            }
            current_doc = self.scorer.next();
        }

        Ok(current_doc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::search::tests::*;

    use core::index::reader::IndexReader;
    use core::index::tests::*;
    use core::search::collector::*;
    use core::util::*;

    #[test]
    fn test_score() {
        let docs = vec![1, 2, 3, 4, 5];
        let bits = MatchAllBits::new(docs.len());
        let mut scorer_box = create_mock_scorer(docs);
        let leaf_reader = MockLeafReader::new(0);
        let index_reader = MockIndexReader::new(vec![leaf_reader]);
        let leaf_reader_context = index_reader.leaves();
        let mut top_collector = TopDocsCollector::new(3);
        {
            let mut bulk_scorer = BulkScorer::new(&mut scorer_box);
            top_collector
                .set_next_reader(&leaf_reader_context[0])
                .unwrap();
            bulk_scorer
                .score(&mut top_collector, Some(&bits), 0, NO_MORE_DOCS)
                .unwrap();
        }

        let top_docs = top_collector.top_docs();
        assert_eq!(top_docs.total_hits(), 5);

        let score_docs = top_docs.score_docs();
        assert_eq!(score_docs.len(), 3);
        assert_eq!(score_docs[0].doc_id(), 5);
        assert_eq!(score_docs[1].doc_id(), 4);
        assert_eq!(score_docs[2].doc_id(), 3);
    }
}
