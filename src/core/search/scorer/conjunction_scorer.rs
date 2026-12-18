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

use core::search::scorer::Scorer;
use core::search::{DocIterator, NO_MORE_DOCS};
use core::util::DocId;

/// Scorer for conjunctions, sets of queries, all of which are required.
pub struct ConjunctionScorer<T: Scorer> {
    lead1: T,
    lead2: T,
    others: Vec<T>,
}

impl<T: Scorer> ConjunctionScorer<T> {
    pub fn new(mut children: Vec<T>) -> ConjunctionScorer<T> {
        assert!(children.len() >= 2);

        children.sort_by(|a, b| a.cost().cmp(&b.cost()));

        let others = children.drain(2..).collect();

        let lead2 = children.remove(1);
        let lead1 = children.remove(0);

        ConjunctionScorer {
            lead1,
            lead2,
            others,
        }
    }

    fn skip_to_approx(&mut self, target: DocId) -> DocId {
        let mut doc = target;

        'advanceHead: loop {
            debug_assert_eq!(self.lead1.doc_id(), doc);

            // find agreement between the two iterators with the lower costs
            // we special case them because they do not need the
            // 'other.doc_id() < target' check that the 'others' iterators need
            let next2 = self.lead2.advance(doc);

            if next2 != doc {
                doc = self.lead1.advance(next2);
                if next2 != doc {
                    continue;
                }
            }

            if doc == NO_MORE_DOCS {
                return doc;
            }

            // then find agreement with other iterators
            for other in &mut self.others {
                // other.doc may already be equal to doc if we "continued advanceHead"
                // on the previous iteration and the advance on the lead scorer exactly matched.
                if other.doc_id() < doc {
                    let next = other.advance(doc);

                    if next > doc {
                        // iterator beyond the current doc - advance lead
                        // and continue to the new highest doc.
                        doc = self.lead1.advance(next);
                        continue 'advanceHead;
                    }
                }
            }
            return doc;
        }
    }
}

impl<T: Scorer> Scorer for ConjunctionScorer<T> {
    fn score(&mut self) -> f64 {
        let mut score: f64 = self.lead1.score();
        score += self.lead2.score();
        for scorer in &mut self.others {
            score += scorer.score();
        }

        score
    }
}

impl<T: Scorer> DocIterator for ConjunctionScorer<T> {
    fn doc_id(&self) -> DocId {
        self.lead1.doc_id()
    }

    fn next(&mut self) -> DocId {
        let doc = self.lead1.next();
        self.skip_to_approx(doc)
    }

    fn advance(&mut self, target: DocId) -> DocId {
        let doc = self.lead1.advance(target);
        self.skip_to_approx(doc)
    }

    fn cost(&self) -> usize {
        self.lead1.cost()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::search::tests::*;

    #[test]
    fn test_mock_doc_iterator_next() {
        let mut it = MockDocIterator::new(vec![1, 2, 3, 4, 5]);

        assert_eq!(it.doc_id(), -1);
        assert_eq!(it.next(), 1);
        assert_eq!(it.doc_id(), 1);

        assert_eq!(it.next(), 2);
        assert_eq!(it.doc_id(), 2);

        assert_eq!(it.next(), 3);
        assert_eq!(it.doc_id(), 3);

        assert_eq!(it.next(), 4);
        assert_eq!(it.doc_id(), 4);

        assert_eq!(it.next(), 5);
        assert_eq!(it.doc_id(), 5);

        assert_eq!(it.next(), NO_MORE_DOCS);
        assert_eq!(it.doc_id(), NO_MORE_DOCS);

        it = MockDocIterator::new(vec![1, 2, 3, 4, 5]);
        assert_eq!(it.advance(4), 4);
    }

    #[test]
    fn test_conjunction_iterator_next() {
        let mut iterator = create_conjunction_scorer();

        assert_eq!(iterator.next(), 2);
        assert_eq!(iterator.doc_id(), 2);

        assert_eq!(iterator.next(), 5);
        assert_eq!(iterator.doc_id(), 5);

        assert_eq!(iterator.next(), NO_MORE_DOCS);
        assert_eq!(iterator.doc_id(), NO_MORE_DOCS);
    }

    #[test]
    fn test_conjunction_iterator_advance() {
        {
            let mut iterator = create_conjunction_scorer();
            // assert!(!iterator.support_two_phase());
            assert_eq!(iterator.advance(1), 2);
            assert_eq!(iterator.doc_id(), 2);
        }

        {
            let mut iterator = create_conjunction_scorer();
            assert_eq!(iterator.advance(2), 2);
            assert_eq!(iterator.doc_id(), 2);

            assert_eq!(iterator.advance(5), 5);
            assert_eq!(iterator.doc_id(), 5);

            assert_eq!(iterator.advance(7), NO_MORE_DOCS);
            assert_eq!(iterator.doc_id(), NO_MORE_DOCS);
        }
    }

    #[test]
    fn test_conjunction_scorer() {
        let mut scorer = create_conjunction_scorer();
        assert_eq!(scorer.doc_id(), -1);
        assert!((scorer.score() + 3.0) < ::std::f64::EPSILON);

        scorer.next();
        assert_eq!(scorer.doc_id(), 2);
        assert!((scorer.score() - 6.0) < ::std::f64::EPSILON);

        scorer.next();
        assert_eq!(scorer.doc_id(), 5);
        assert!((scorer.score() - 15.0) < ::std::f64::EPSILON);

        scorer.next();
        assert_eq!(scorer.doc_id(), NO_MORE_DOCS);
    }

    fn create_conjunction_scorer() -> ConjunctionScorer<MockSimpleScorer<MockDocIterator>> {
        let s1 = create_mock_scorer(vec![1, 2, 3, 4, 5]);
        let s2 = create_mock_scorer(vec![2, 5]);
        let s3 = create_mock_scorer(vec![2, 3, 4, 5]);

        ConjunctionScorer::new(vec![s1, s2, s3])
    }
}
