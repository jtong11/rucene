#!/bin/sh

#cat > /usr/local/cargo/config <<EOF
#[source.crates-io]
#registry = "https://github.com/rust-lang/crates.io-index"
#replace-with = 'ustc'
#[source.ustc]
#registry = "git://mirrors.ustc.edu.cn/crates.io-index"
#EOF
#
#echo "*** Cargo configuration [/usr/local/cargo/config] ***\n" \
#    && cat /usr/local/cargo/config \
#    && echo

export RUSTUP_DIST_SERVER="https://rsproxy.cn"
export RUSTUP_UPDATE_ROOT="https://rsproxy.cn/rustup"
cargo clean

eval `ssh-agent -s`
ssh-add
cargo build --release

if [ $? != 0 ];
then
  echo "timeout, build with gfw."
  HTTP_PROXY=http://gfw.in.zhihu.com:18080 HTTPS_PROXY=http://gfw.in.zhihu.com:18080 cargo build --release
fi

