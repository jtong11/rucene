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
use core::highlight::frag_list_builder::SimpleFragListBuilder;
use core::highlight::fragments_builder::BaseFragmentsBuilder;
use core::highlight::{
    Encoder, FieldFragList, FieldPhraseList, FieldQuery, FieldTermStack, FragListBuilder,
    FragmentsBuilder, HighlightStoredField,
};

use core::index::reader::{IndexReader, LeafReaderContext};
use core::search::query::Query;
use core::util::DocId;
use error::Result;

use std::i32;

const DEFAULT_PHRASE_HIGHLIGHT: bool = true;
const DEFAULT_FIELD_MATCH: bool = true;
const DEFAULT_PHRASE_LIMIT: i32 = 256;

pub struct FastVectorHighlighter {
    pub phrase_highlight: bool,
    pub field_match: bool,
    frag_list_builder: Box<dyn FragListBuilder>,
    fragments_builder: BaseFragmentsBuilder,
    pub phrase_limit: i32,
}

impl Default for FastVectorHighlighter {
    fn default() -> Self {
        Self::new(None, None, None, None, None)
    }
}

impl FastVectorHighlighter {
    pub fn new(
        phrase_highlight: Option<bool>,
        field_match: Option<bool>,
        frag_list_builder: Option<Box<dyn FragListBuilder>>,
        fragments_builder: Option<BaseFragmentsBuilder>,
        phrase_limit: Option<i32>,
    ) -> FastVectorHighlighter {
        FastVectorHighlighter {
            phrase_highlight: match phrase_highlight {
                Some(x) => x,
                None => DEFAULT_PHRASE_HIGHLIGHT,
            },
            field_match: match field_match {
                Some(x) => x,
                None => DEFAULT_FIELD_MATCH,
            },
            frag_list_builder: match frag_list_builder {
                Some(x) => x,
                None => Box::new(SimpleFragListBuilder::new(None)),
            },
            fragments_builder: match fragments_builder {
                Some(x) => x,
                None => BaseFragmentsBuilder::new(None, None, None),
            },
            phrase_limit: match phrase_limit {
                Some(x) => x,
                None => DEFAULT_PHRASE_LIMIT,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_best_fragments<C: Codec>(
        &mut self,
        field_query: &mut FieldQuery,
        reader: &LeafReaderContext<'_, C>,
        doc_id: DocId,
        field_name: &str,
        stored_field: HighlightStoredField,
        frag_char_size: i32,
        max_num_fragments: Option<i32>,
        frag_list_builder: Option<&dyn FragListBuilder>,
        fragments_builder: Option<&BaseFragmentsBuilder>,
        pre_tags: Option<&[String]>,
        post_tags: Option<&[String]>,
        encoder: Option<&dyn Encoder>,
        score_order: Option<bool>,
    ) -> Result<Vec<String>> {
        let frag_list_builder = match frag_list_builder {
            Some(builder) => builder,
            None => self.frag_list_builder.as_ref(),
        };

        let mut field_frag_list = self.get_field_frag_list(
            frag_list_builder,
            field_query,
            reader,
            doc_id,
            field_name,
            frag_char_size,
        )?;

        let fragments_builder = match fragments_builder {
            Some(builder) => builder,
            None => &self.fragments_builder,
        };

        fragments_builder.create_fragments(
            reader.parent,
            doc_id,
            stored_field,
            field_frag_list.as_mut(),
            pre_tags,
            post_tags,
            max_num_fragments,
            encoder,
            score_order,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_best_fragments_with_tags_fields<C: Codec>(
        &mut self,
        field_query: &mut FieldQuery,
        reader: &LeafReaderContext<'_, C>,
        doc_id: DocId,
        stored_field: HighlightStoredField,
        matched_fields: &[String],
        frag_char_size: i32,
        max_num_fragments: Option<i32>,
        frag_list_builder: &dyn FragListBuilder,
        fragments_builder: &BaseFragmentsBuilder,
        pre_tags: Option<&[String]>,
        post_tags: Option<&[String]>,
        encoder: Option<&dyn Encoder>,
        score_ordered: Option<bool>,
    ) -> Result<Vec<String>> {
        let mut field_frag_list = self.get_fields_frag_list(
            frag_list_builder,
            field_query,
            reader,
            doc_id,
            matched_fields,
            frag_char_size,
        )?;

        fragments_builder.create_fragments(
            reader.parent,
            doc_id,
            stored_field,
            field_frag_list.as_mut(),
            pre_tags,
            post_tags,
            max_num_fragments,
            encoder,
            score_ordered,
        )
    }

    pub fn get_field_query<C: Codec>(
        &self,
        query: &dyn Query<C>,
        reader: Option<&dyn IndexReader<Codec = C>>,
    ) -> Result<FieldQuery> {
        FieldQuery::new(query, reader, self.phrase_highlight, self.field_match)
    }

    fn get_field_frag_list<C: Codec>(
        &self,
        frag_list_builder: &dyn FragListBuilder,
        field_query: &FieldQuery,
        reader: &LeafReaderContext<'_, C>,
        doc_id: DocId,
        field: &str,
        frag_char_size: i32,
    ) -> Result<Box<dyn FieldFragList>> {
        let mut field_term_stack = FieldTermStack::new(reader, doc_id, field, field_query)?;
        let field_phrase_list =
            FieldPhraseList::new(&mut field_term_stack, field_query, self.phrase_limit);

        frag_list_builder.create_field_frag_list(&field_phrase_list, frag_char_size)
    }

    fn get_fields_frag_list<C: Codec>(
        &self,
        frag_list_builder: &dyn FragListBuilder,
        field_query: &FieldQuery,
        reader: &LeafReaderContext<'_, C>,
        doc_id: DocId,
        matched_fields: &[String],
        frag_char_size: i32,
    ) -> Result<Box<dyn FieldFragList>> {
        assert!(!matched_fields.is_empty());

        let mut to_merge: Vec<FieldPhraseList> = Vec::with_capacity(matched_fields.len());
        for field in matched_fields {
            let mut stack = FieldTermStack::new(reader, doc_id, field, field_query)?;
            to_merge.push(FieldPhraseList::new(
                &mut stack,
                field_query,
                self.phrase_limit,
            ));
        }

        let field_phrase_list = FieldPhraseList::merge_new(to_merge);

        frag_list_builder.create_field_frag_list(&field_phrase_list, frag_char_size)
    }
}

#[cfg(test)]
pub mod tests {
    use core::analysis::WhitespaceTokenizer;
    use core::codec::{Codec, Lucene62Codec};
    use core::doc::{Field, FieldType, Fieldable, IndexOptions, Term};
    use core::highlight::{
        BaseFragmentsBuilder, DefaultEncoder, Encoder, FastVectorHighlighter, FieldQuery,
        FragListBuilder, HighlightStoredField, SimpleBoundaryScanner, SimpleFragListBuilder,
        DEFAULT_BOUNDARY_CHARS, DEFAULT_MAX_SCAN,
    };
    use core::index::merge::{ConcurrentMergeScheduler, TieredMergePolicy};
    use core::index::reader::{IndexReader, LeafReaderContext, StandardDirectoryReader};
    use core::index::writer::default_index_writer;
    use core::search::query::{BooleanQuery, Query, TermQuery};
    use core::store::directory::{close_dir, FSDirectory};
    use core::util::DocId;
    use error::Result;
    use std::io;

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

    /// default for whether to highlight fields based on the source even if stored separately
    const DEFAULT_FORCE_SOURCE: bool = false;
    /// default for whether a field should be highlighted only if a query matches that field
    const DEFAULT_REQUIRE_FIELD_MATCH: bool = true;
    /// default for whether <tt>fvh</tt> should provide highlighting on filter clauses
    const DEFAULT_HIGHLIGHT_FILTER: bool = false;
    /// default for highlight fragments being ordered by score
    const DEFAULT_SCORE_ORDERED: bool = false;
    /// the default encoder setting
    const DEFAULT_ENCODER: &str = "default";
    /// default for the maximum number of phrases the fvh will consider
    const DEFAULT_PHRASE_LIMIT: i32 = 256;
    /// default for fragment size when there are no matches
    const DEFAULT_NO_MATCH_SIZE: i32 = 0;
    /// the default number of fragments for highlighting
    const DEFAULT_NUMBER_OF_FRAGMENTS: i32 = 1;
    /// the default number of fragments size in characters
    const DEFAULT_FRAGMENT_CHAR_SIZE: i32 = 100;
    /// the default opening tag
    const DEFAULT_PRE_TAGS: &str = "<em>";
    /// the default closing tag
    const DEFAULT_POST_TAGS: &str = "</em>";

    // Field options that default to null or -1 are often set to their real default in
    // HighlighterParseElement#parse
    #[derive(Clone)]
    pub struct HighlightOption {
        pub field: String,
        pub stored_field: HighlightStoredField,
        pub fragment_char_size: i32,
        pub number_of_fragments: i32,
        pub fragment_offset: i32,
        pub encoder: String,
        pub pre_tags: Vec<String>,
        pub post_tags: Vec<String>,
        pub score_ordered: bool,
        pub highlight_filter: bool,
        pub require_field_match: bool,
        pub highlighter_type: String,
        pub force_source: bool,
        // pub fragmenter: String,
        pub boundary_max_scan: i32,
        pub boundary_chars: Vec<char>,
        // pub highlight_query: TermQuery,
        pub no_match_size: i32,
        pub phrase_limit: i32,
    }

    impl Default for HighlightOption {
        fn default() -> Self {
            HighlightOption {
                field: "title".to_string(),
                stored_field: HighlightStoredField {
                    field: "title.raw".to_string(),
                    value: "".to_string(),
                },
                fragment_char_size: DEFAULT_FRAGMENT_CHAR_SIZE,
                number_of_fragments: DEFAULT_NUMBER_OF_FRAGMENTS,
                fragment_offset: -1,
                encoder: DEFAULT_ENCODER.to_string(),
                pre_tags: vec![DEFAULT_PRE_TAGS.to_string()],
                post_tags: vec![DEFAULT_POST_TAGS.to_string()],
                score_ordered: DEFAULT_SCORE_ORDERED,
                highlight_filter: DEFAULT_HIGHLIGHT_FILTER,
                require_field_match: DEFAULT_REQUIRE_FIELD_MATCH,
                highlighter_type: "fvh".to_string(),
                force_source: DEFAULT_FORCE_SOURCE,
                // fragmenter: String::from("default"),
                boundary_max_scan: DEFAULT_MAX_SCAN,
                boundary_chars: SimpleBoundaryScanner::boundary_chars_to_vec(
                    DEFAULT_BOUNDARY_CHARS,
                ),
                // highlight_query:TermQuery::new(),
                no_match_size: DEFAULT_NO_MATCH_SIZE,
                // options:HashMap::new(),
                phrase_limit: DEFAULT_PHRASE_LIMIT,
            }
        }
    }

    impl HighlightOption {
        pub fn with_option(
            field: &str,
            stored_field: HighlightStoredField,
            number_of_fragments: usize,
            fragment_size: usize,
        ) -> HighlightOption {
            let mut field_option = HighlightOption::default();

            field_option.field = field.to_string();
            field_option.stored_field = stored_field;
            field_option.number_of_fragments = number_of_fragments as i32;
            field_option.fragment_char_size = fragment_size as i32;

            field_option
        }
    }

    pub struct HighlightBuilder {
        frag_list_builder: Box<dyn FragListBuilder>,
        fragments_builder: BaseFragmentsBuilder,
    }

    impl HighlightBuilder {
        pub fn new(
            frag_list_builder: Box<dyn FragListBuilder>,
            fragments_builder: BaseFragmentsBuilder,
        ) -> HighlightBuilder {
            HighlightBuilder {
                frag_list_builder,
                fragments_builder,
            }
        }
    }

    pub struct HighlighterEntry {
        fvh: FastVectorHighlighter,
        highlight_builder: HighlightBuilder,
        field_match_field_query: FieldQuery,
    }

    impl HighlighterEntry {
        pub fn with_query<C: Codec, IR: IndexReader<Codec = C> + ?Sized>(
            query: &dyn Query<C>,
            reader: &IR,
        ) -> Self {
            HighlighterEntry {
                fvh: FastVectorHighlighter::new(None, None, None, None, None),
                highlight_builder: HighlightBuilder::new(
                    Box::new(SimpleFragListBuilder::new(None)),
                    BaseFragmentsBuilder::new(None, None, None),
                ),
                field_match_field_query: FieldQuery::new(query, Some(reader), false, true).unwrap(),
            }
        }
    }

    pub struct EsFastVectorHighlighter {}

    impl EsFastVectorHighlighter {
        pub fn new() -> Self {
            EsFastVectorHighlighter {}
        }

        pub fn highlight<C: Codec>(
            &mut self,
            leaf_reader: &LeafReaderContext<'_, C>,
            doc_id: DocId, // global id
            hl_entry: &mut HighlighterEntry,
            field_option: &HighlightOption,
            // field_type: &FieldType,
        ) -> Result<Vec<String>> {
            // if !Self::can_be_highlighted(field_type) {
            //     return Ok(vec![]);
            // }

            let number_of_fragments = if field_option.number_of_fragments <= 0 {
                DEFAULT_NUMBER_OF_FRAGMENTS
            } else {
                field_option.number_of_fragments
            };

            let fragment_char_size = if field_option.fragment_char_size <= 20 {
                DEFAULT_FRAGMENT_CHAR_SIZE
            } else {
                field_option.fragment_char_size
            };

            let encoder: Box<dyn Encoder> = Box::new(DefaultEncoder::default());

            let fvh = &mut hl_entry.fvh;
            let highlight_builder = &hl_entry.highlight_builder;

            // we highlight against the low level reader and docId, because if we load source, we
            // want to reuse it if possible Only send matched fields if they were
            // requested to save time.
            let fragments = fvh.get_best_fragments(
                &mut hl_entry.field_match_field_query,
                leaf_reader,
                doc_id,
                &field_option.field,
                field_option.stored_field.clone(),
                fragment_char_size,
                Some(number_of_fragments),
                Some(highlight_builder.frag_list_builder.as_ref()),
                Some(&highlight_builder.fragments_builder),
                Some(&field_option.pre_tags),
                Some(&field_option.post_tags),
                Some(encoder.as_ref()),
                Some(field_option.score_ordered),
            )?;

            Ok(fragments)
        }

        pub fn highlight_for_test<C: Codec>(
            &mut self,
            leaf_reader: &LeafReaderContext<'_, C>,
            doc_id: DocId, // global id
            hl_entry: &mut HighlighterEntry,
            field_option: &HighlightOption,
            // field_type: &FieldType,
        ) -> Result<Vec<String>> {
            // if !Self::can_be_highlighted(field_type) {
            //     return Ok(vec![]);
            // }

            let number_of_fragments = if field_option.number_of_fragments <= 0 {
                DEFAULT_NUMBER_OF_FRAGMENTS
            } else {
                field_option.number_of_fragments
            };

            let fragment_char_size = if field_option.fragment_char_size <= 20 {
                DEFAULT_FRAGMENT_CHAR_SIZE
            } else {
                field_option.fragment_char_size
            };

            let encoder: Box<dyn Encoder> = Box::new(DefaultEncoder::default());

            let fvh = &mut hl_entry.fvh;
            let highlight_builder = &hl_entry.highlight_builder;

            // we highlight against the low level reader and docId, because if we load source, we
            // want to reuse it if possible Only send matched fields if they were
            // requested to save time.
            let fragments = fvh.get_best_fragments_with_tags_fields(
                &mut hl_entry.field_match_field_query,
                leaf_reader,
                doc_id,
                field_option.stored_field.clone(),
                &[field_option.stored_field.field.to_string()],
                fragment_char_size,
                Some(number_of_fragments),
                highlight_builder.frag_list_builder.as_ref(),
                &highlight_builder.fragments_builder,
                Some(&field_option.pre_tags),
                Some(&field_option.post_tags),
                Some(encoder.as_ref()),
                Some(field_option.score_ordered),
            )?;

            Ok(fragments)
        }

        #[allow(dead_code)]
        pub fn can_be_highlighted(field_type: &FieldType) -> bool {
            field_type.stored()
                && field_type.store_term_vectors()
                && field_type.store_term_vector_offsets()
                && field_type.store_term_vector_positions()
        }
    }

    #[test]
    fn test_search_highlight() {
        let dir_name = "/tmp/test_search_highlight";
        let (directory, index_writer) = default_index_writer(dir_name);

        let mut doc: Vec<Box<dyn Fieldable>> = vec![];
        let field = "title".to_string();
        let value = "心情 不好 的 时候 ， 你 都是 怎样 哄 自己 开心 ？".to_string();
        doc.push(Box::new(new_index_text_field(field.clone(), value.clone())));

        index_writer.add_document(doc).unwrap();
        index_writer.commit().unwrap();

        let index_reader = StandardDirectoryReader::<
            FSDirectory,
            Lucene62Codec,
            ConcurrentMergeScheduler,
            TieredMergePolicy,
        >::open(directory.clone())
        .unwrap();

        let term1 = Box::new(TermQuery::new(
            Term::new(field.clone(), "自己".as_bytes().to_vec()),
            1.0,
            None,
        ));
        let term2 = Box::new(TermQuery::new(
            Term::new(field.clone(), "开心".as_bytes().to_vec()),
            1.0,
            None,
        ));
        let query = BooleanQuery::build(vec![], vec![term1, term2], vec![], vec![], 1).unwrap();
        let field_option = HighlightOption::with_option(
            &field,
            HighlightStoredField {
                field: field.clone(),
                value: value.clone(),
            },
            30,
            1,
        );

        let mut highlighter = EsFastVectorHighlighter::new();
        let mut hl_entry = HighlighterEntry::with_query(query.as_ref(), &index_reader);

        let doc_id = 0;
        let leaf_reader = index_reader.leaf_reader_for_doc(doc_id);
        let fragments = highlighter
            .highlight(&leaf_reader, doc_id, &mut hl_entry, &field_option)
            .unwrap();

        assert_eq!(fragments.len(), 1);
        assert_eq!(
            fragments[0],
            "心情 不好 的 时候 ， 你 都是 怎样 哄 <em>自己</em> <em>开心</em> ？ "
        );

        let fragments = highlighter
            .highlight_for_test(&leaf_reader, doc_id, &mut hl_entry, &field_option)
            .unwrap();

        assert_eq!(fragments.len(), 1);
        assert_eq!(
            fragments[0],
            "心情 不好 的 时候 ， 你 都是 怎样 哄 <em>自己</em> <em>开心</em> ？ "
        );

        close_dir(dir_name).unwrap();
    }
}
