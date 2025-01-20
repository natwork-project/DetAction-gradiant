# !/bin/sh
# gen-badges.sh
#
# Project: None
# Created @ 11/07/24 12:33:58.369000
#
# Copyright (c) 2024 GRADIANT
# All Rights Reserved

poetry run pytest tests --doctest-modules --junit-xml=reports/junit/junit-test-report.xml --cov --cov-config=.coveragerc --cov-report=xml:reports/coverage/cov.xml --cov-report=lcov:reports/coverage/cov.lcov

rm reports/flake8/flake8stats.txt
poetry run flake8 com_natwork_pr_01531_detaction --exit-zero --statistics --tee --output-file reports/flake8/flake8stats.txt

poetry run genbadge tests -i reports/junit/junit-test-report.xml -o reports/badges/junit-tests-badge.svg
poetry run genbadge flake8 -i reports/flake8/flake8stats.txt -o reports/badges/flake8-badge.svg
poetry run genbadge coverage -i reports/coverage/cov.xml -o reports/badges/cov-badge.svg
