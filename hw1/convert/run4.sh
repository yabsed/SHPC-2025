#!/bin/bash

make
./convert double 3.1415 > tmp.txt
diff out4.txt tmp.txt
