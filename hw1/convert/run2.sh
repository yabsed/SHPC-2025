#!/bin/bash

make
./convert long -550 > tmp.txt
diff out2.txt tmp.txt
