#!/bin/bash

make
./convert int 4155 > tmp.txt
diff out1.txt tmp.txt