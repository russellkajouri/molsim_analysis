PYTHON ?= python3
DOCS_DIR ?= docs
DOCS_PORT ?= 8080

PACKAGE_NAME = src/molsim_analysis

.PHONY: help docs-install docs docs-html

help:
	@echo "make docs-install  Install the package and API documentation tools"
	@echo "make docs          Serve API documentation at http://localhost:$(DOCS_PORT)"
	@echo "make docs-html     Generate HTML documentation in $(DOCS_DIR)/"

docs-install:
	$(PYTHON) -m pip install ".[docs]"

docs:
	$(PYTHON) -m pdoc --docformat numpy --port $(DOCS_PORT) ${PACKAGE_NAME}

docs-html:
	$(PYTHON) -m pdoc --docformat numpy -o "$(DOCS_DIR)" ${PACKAGE_NAME}
