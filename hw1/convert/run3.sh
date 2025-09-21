#!/bin/bash

make
./convert float 3.1415 > tmp.txt
diff out3.txt tmp.txt
