#!/bin/bash

if [ "$BUILD_TYPE" == "master" ] && [ "$BUILD_STATUS" == "success" ]; then
  echo "trigger rucene server rebuild"
  curl --request POST --url http://build.in.zhihu.com/api/v1/apps/zhsearch-rucene/jobs/master/rebuild_last --header 'x-lavie-token: 553cde87a51087dce7a7f22dc3165d99'
fi
