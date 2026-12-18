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
use core::search::scorer::{FeatureResult, Scorer};
use core::search::searcher::SearchPlanBuilder;
use core::search::{DocIterator, NO_MORE_DOCS};
use core::util::DocId;
use core::util::IndexedContext;
use error::Result;

use std::fmt;
use std::sync::Arc;

const FILTER_QUERY: &str = "filter_query";

pub trait FilterFunction<C: Codec>: fmt::Display {
    fn leaf_function(
        &self,
        leaf_reader: &LeafReaderContext<'_, C>,
    ) -> Result<Box<dyn LeafFilterFunction>>;
}

pub trait LeafFilterFunction: Send + Sync {
    /// return true if matching doc can be collected, else the doc would be skipped
    fn matches(&mut self, doc_id: DocId) -> bool;
}

/// a `Query` wrapper that do extra filters for matched docs
pub struct FilterQuery<C: Codec> {
    query: Box<dyn Query<C>>,
    filters: Vec<Arc<dyn FilterFunction<C>>>,
}

impl<C: Codec> FilterQuery<C> {
    pub fn new(query: Box<dyn Query<C>>, filters: Vec<Arc<dyn FilterFunction<C>>>) -> Self {
        FilterQuery { query, filters }
    }
}

impl<C: Codec> Query<C> for FilterQuery<C> {
    fn create_weight(
        &self,
        searcher: &dyn SearchPlanBuilder<C>,
        needs_scores: bool,
    ) -> Result<Box<dyn Weight<C>>> {
        let mut filters = Vec::with_capacity(self.filters.len());
        for f in &self.filters {
            filters.push(Arc::clone(f));
        }
        Ok(Box::new(FilterWeight {
            weight: self.query.create_weight(searcher, needs_scores)?,
            filters,
        }))
    }

    fn extract_terms(&self) -> Vec<TermQuery> {
        self.query.extract_terms()
    }

    fn as_any(&self) -> &dyn (::std::any::Any) {
        self
    }
}

impl<C: Codec> fmt::Display for FilterQuery<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let filters_fmt: Vec<String> = self
            .filters
            .as_slice()
            .iter()
            .map(|q| format!("{}", q))
            .collect();
        write!(
            f,
            "FilterQuery(query: {}, filter: {})",
            &self.query,
            filters_fmt.join(", ")
        )
    }
}

struct FilterWeight<C: Codec> {
    weight: Box<dyn Weight<C>>,
    filters: Vec<Arc<dyn FilterFunction<C>>>,
}

impl<C: Codec> Weight<C> for FilterWeight<C> {
    fn create_scorer(
        &self,
        reader_context: &LeafReaderContext<'_, C>,
    ) -> Result<Option<Box<dyn Scorer>>> {
        if let Some(scorer) = self.weight.create_scorer(reader_context)? {
            let mut filters = Vec::with_capacity(self.filters.len());
            for filter in &self.filters {
                filters.push(filter.leaf_function(reader_context)?);
            }
            Ok(Some(Box::new(FilterScorer { scorer, filters })))
        } else {
            Ok(None)
        }
    }

    fn query_type(&self) -> &'static str {
        FILTER_QUERY
    }

    fn normalize(&mut self, norm: f64, boost: f64) {
        self.weight.normalize(norm, boost)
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

impl<C: Codec> fmt::Display for FilterWeight<C> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let filters_fmt: Vec<String> = self
            .filters
            .as_slice()
            .iter()
            .map(|q| format!("{}", q))
            .collect();
        write!(
            f,
            "FilterQuery(query: {}, filter: {})",
            &self.weight,
            filters_fmt.join(", ")
        )
    }
}

struct FilterScorer {
    scorer: Box<dyn Scorer>,
    filters: Vec<Box<dyn LeafFilterFunction>>,
}

impl FilterScorer {
    fn two_phase_next(&mut self) -> DocId {
        let mut doc = self.doc_id();
        loop {
            if doc == NO_MORE_DOCS {
                return NO_MORE_DOCS;
            } else if self.matches() {
                return doc;
            }
            doc = self.scorer.next();
        }
    }

    fn matches(&mut self) -> bool {
        let doc = self.doc_id();
        for filter in &mut self.filters {
            if !filter.matches(doc) {
                return false;
            }
        }
        // self.scorer.matches()
        true
    }
}

impl DocIterator for FilterScorer {
    fn doc_id(&self) -> DocId {
        self.scorer.doc_id()
    }

    fn next(&mut self) -> DocId {
        self.scorer.next();
        self.two_phase_next()
    }

    fn advance(&mut self, target: DocId) -> DocId {
        self.scorer.advance(target);
        self.two_phase_next()
    }

    fn cost(&self) -> usize {
        self.scorer.cost()
    }
}

impl Scorer for FilterScorer {
    fn score(&mut self) -> f64 {
        self.scorer.score()
    }

    fn score_context(&mut self) -> Result<IndexedContext> {
        self.scorer.score_context()
    }

    fn score_feature(&mut self) -> Result<Vec<FeatureResult>> {
        self.scorer.score_feature()
    }
}
