Message definitions of SAPIENT, BSI Flex 335 v2.0, copied unchanged from <https://github.com/dstl/SAPIENT-Proto-Files>
(commit 244a741, Crown owned copyright, Apache License 2.0, see `LICENCE.txt`).

`bsi_flex_335_v2_0.binpb` is the compiled descriptor set that `droneisac/sapient.py` loads, so no code generation is
needed at run time. To rebuild it: `python -m grpc_tools.protoc -I. --include_imports
--descriptor_set_out=bsi_flex_335_v2_0.binpb sapient_msg/bsi_flex_335_v2_0/sapient_message.proto`
