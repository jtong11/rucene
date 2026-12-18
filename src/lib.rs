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

#![recursion_limit = "1024"]
#![allow(clippy::cast_lossless)]

#[macro_use]
extern crate error_chain;
#[macro_use]
extern crate lazy_static;
#[macro_use]
extern crate log;
extern crate rand;
extern crate regex;
extern crate serde;
#[macro_use]
extern crate serde_derive;
extern crate serde_json;

extern crate alloc;
extern crate byteorder;
extern crate crc;
extern crate crossbeam;
extern crate flate2;
extern crate memmap2;
extern crate num_cpus;
extern crate num_traits;
extern crate thread_local;
extern crate unicode_reader;
#[macro_use]
extern crate crunchy;

// `error_chain::bail!` expands to `return Err(...);`. The trailing semicolon
// warns when the macro is used in expression position. This definition is the
// same macro without that semicolon, and it shadows the imported one.
macro_rules! bail {
    ($e:expr) => {
        return Err($e.into())
    };
    ($fmt:expr, $($arg:tt)+) => {
        return Err(format!($fmt, $($arg)+).into())
    };
}

/// Delegates `Directory` methods to the inner directory of a `FilterDirectory`.
///
/// A nightly `default impl` used to provide these bodies for every filter
/// directory. Stable Rust has no specialization, so each impl calls this macro
/// for the methods it does not override. `FilterDirectory` must be in scope at
/// the call site.
macro_rules! delegate_filter_directory {
    ($($name:ident),+ $(,)?) => {
        $(delegate_filter_directory!(@ $name);)+
    };
    (@ list_all) => {
        fn list_all(&self) -> crate::error::Result<Vec<String>> {
            FilterDirectory::dir(self).list_all()
        }
    };
    (@ file_length) => {
        fn file_length(&self, name: &str) -> crate::error::Result<i64> {
            FilterDirectory::dir(self).file_length(name)
        }
    };
    (@ delete_file) => {
        fn delete_file(&self, name: &str) -> crate::error::Result<()> {
            FilterDirectory::dir(self).delete_file(name)
        }
    };
    (@ sync) => {
        fn sync(
            &self,
            name: &::std::collections::HashSet<String>,
        ) -> crate::error::Result<()> {
            FilterDirectory::dir(self).sync(name)
        }
    };
    (@ sync_meta_data) => {
        fn sync_meta_data(&self) -> crate::error::Result<()> {
            FilterDirectory::dir(self).sync_meta_data()
        }
    };
    (@ rename) => {
        fn rename(&self, source: &str, dest: &str) -> crate::error::Result<()> {
            FilterDirectory::dir(self).rename(source, dest)
        }
    };
    (@ copy_from) => {
        fn copy_from<Src: crate::core::store::directory::Directory>(
            &self,
            from: ::std::sync::Arc<Src>,
            src: &str,
            dest: &str,
            ctx: &crate::core::store::IOContext,
        ) -> crate::error::Result<()> {
            FilterDirectory::dir(self).copy_from(from, src, dest, ctx)
        }
    };
    (@ create_files) => {
        fn create_files(&self) -> ::std::collections::HashSet<String> {
            FilterDirectory::dir(self).create_files()
        }
    };
    (@ resolve) => {
        fn resolve(&self, name: &str) -> ::std::path::PathBuf {
            FilterDirectory::dir(self).resolve(name)
        }
    };
}

pub mod core;
pub mod error;
