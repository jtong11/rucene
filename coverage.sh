
cargo install grcov
rustup component add llvm-tools-preview

export RUSTFLAGS="-Zinstrument-coverage"
LLVM_PROFILE_FILE="rucene-%p-%m.profraw" cargo test

rm -rf ./target/coverage
grcov . --binary-path ./target/debug/ -s . -t html --branch --ignore-not-existing --ignore "/*" -o ./target/coverage
rm -rf ./rucene-*.profraw

