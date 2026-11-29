src/io/shortest_decimal.cuh ports the shortest round-trip digit search of Ryu
(https://github.com/ulfjack/ryu, Copyright 2018 Ulf Adams) at commit
4c0618b0e44f7ef027ebae05d2cc7812048f7c8f to device code: ryu/d2s.c,
ryu/d2s_intrinsics.h and ryu/common.h, and the tables of
ryu/d2s_full_table.h. Ryu may be used under the Apache License, Version 2.0
(LICENSE-Apache2) or the Boost Software License, Version 1.0
(LICENSE-Boost); both are copied unchanged from that commit, and this port
uses it under the Apache License, Version 2.0. The changes are stated in the
port's header comment.
