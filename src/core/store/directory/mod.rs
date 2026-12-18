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

mod directory;

pub use self::directory::*;

mod fs_directory;

pub use self::fs_directory::*;

mod mmap_directory;

pub use self::mmap_directory::*;

mod tracking_directory_wrapper;

pub use self::tracking_directory_wrapper::*;

use error::Result;
use std::fs::{create_dir_all, remove_dir_all};
use std::path::Path;

pub fn open_dir(path: &str) -> Result<FSDirectory> {
    // create index directory
    let dir_path = Path::new(path);
    if dir_path.exists() {
        remove_dir_all(&dir_path)?;
        create_dir_all(&dir_path)?;
    }

    FSDirectory::with_path(&dir_path)
}

pub fn close_dir(path: &str) -> Result<()> {
    // create index directory
    let dir_path = Path::new(path);
    if dir_path.exists() {
        remove_dir_all(&dir_path)?;
    }

    Ok(())
}
