#!/bin/bash

docker run --rm -it \
    --name jpose_natwork \
    -v "/c/Users/jpose/OneDrive\ -\ gradiant.org/Escritorio/NATWORK/Code/Common_framework/COM-NATWORK-PR-01531-DetAction:/app/COM-NATWORK-PR-01531-DetAction" \
    harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:latest
