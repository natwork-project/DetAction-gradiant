#!/bin/bash

MONGO_CONTAINER=mongo

: 'open5gs-dbctl: Open5GS Database Configuration Tool (0.9.1)
COMMANDS:
   add {imsi key opc}: adds a user to the database with default values
   add {imsi ip key opc}: adds a user to the database with default values and a IPv4 address for the UE
   addT1 {imsi key opc}: adds a user to the database with 3 differents apns
   addT1 {imsi ip key opc}: adds a user to the database with 3 differents apns and the same IPv4 address for the each apn
   remove {imsi}: removes a user from the database
   reset: WIPES OUT the database and restores it to an empty default
   static_ip {imsi ip4}: adds a static IP assignment to an already-existing user
   static_ip6 {imsi ip6}: adds a static IPv6 assignment to an already-existing user
   type {imsi type}: changes the PDN-Type of the first PDN: 0 = IPv4, 1 = IPv6, 2 = IPv4v6, 3 = v4 OR v6
   help: displays this message and exits
   default values are as follows: APN "internet", dl_bw/ul_bw 1 Gbps, PGW address is 127.0.0.3, IPv4 only
'

docker cp open5gs-dbctl $MONGO_CONTAINER:/

docker exec -ti $MONGO_CONTAINER /open5gs-dbctl add_ue_with_slice 999700000053419 DDD0C30B2847108319B66C222B12DCAE 668DCCE98E58871288454100B3DAB8C2 internet 1 111111
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl add_ue_with_slice 999700000053413 E4902EF16990CD9BB1FCC283D42D60EE 7309B7233842606E80C64DF837A6C9B7 internet 1 111111
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl add_ue_with_slice 999700000053416 E8F2A5B551FC6C0E62CCDDA0A8DBF037 32A582B1B27FA0B5D7A5A679E672FC7A internet 1 111111
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl add_ue_with_slice 999700000053417 E9E0422B8B8706B4FB018A66D24322FD 6081AE639F446D29892EB6084B087391 internet 1 111111
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl add_ue_with_slice 999700000168310 EB2B14F1776D81C8FC95690585B3D164 F41892E81070971958AF9A4389475E64 internet 1 111111
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl add_ue_with_slice 999700000168311 0ED446B09566E43773FA60B70E9BE45A 3F8054747AEE46964B56014207C7DE9F internet 1 111111
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl add_ue_with_slice 999700000168312 A8A7B43542F33F9586D4F528D4DB65E0 88C87C50C2637D147EC9B5D06DE4CB6A internet 1 111111


docker exec -ti $MONGO_CONTAINER /open5gs-dbctl static_ip 999700000053419 10.45.0.10
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl static_ip 999700000053413 10.45.0.20
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl static_ip 999700000168311 10.45.0.15
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl static_ip 999700000053416 10.45.0.30
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl static_ip 999700000168310 10.45.0.25
docker exec -ti $MONGO_CONTAINER /open5gs-dbctl static_ip 999700000168312 10.45.0.45

