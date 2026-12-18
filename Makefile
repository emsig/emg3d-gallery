help:
	@echo "Commands:"
	@echo ""
	@echo "  install        conda env create -f environment.yml"
	@echo "  install-mkl    conda env create -f environment_mkl.yml"
	@echo "  flake8         style check with flake8"
	@echo "  html           build docs (update existing)"
	@echo "  html-noplot    as above, without gallery"
	@echo "  example FILE=  build particular example"
	@echo "  html-clean     build docs (new, removing any existing)"
	@echo "  preview        renders docs in Browser"
	@echo "  linkcheck      check all links in docs"
	@echo "  linkcheck-noplot"
	@echo "  deploy         deploy gallery to gh-pages (as is; run doc before)"
	@echo "  clean          clean up all generated files"
	@echo "  remove         remove conda-env emg3d-gallery"
	@echo ""

install:
	conda env create -f environment.yml

install-mkl:
	conda env create -f environment_mkl.yml

remove:
	conda remove --name emg3d-gallery --all

flake8:
	flake8 docs/conf.py examples/

html:
	cd docs && make html

html-noplot:
	cd docs && make html-noplot

html-clean:
	cd docs && rm -rf gallery/*/ && rm -rf _build/ && make html

example:
	cd docs && sphinx-build -D sphinx_gallery_conf.filename_pattern=$(FILE) -b html -d _build/doctrees . _build/html

preview:
	python -c "import pathlib, webbrowser; webbrowser.open(pathlib.Path('docs/_build/html/index.html').resolve().as_uri())"

linkcheck:
	cd docs && make linkcheck

linkcheck-noplot:
	cd docs && make linkcheck-noplot

# One shell for all steps, so that the git commands run inside tmp/ (works
# with any make, unlike .ONESHELL, which requires GNU make >= 3.82). Stops at
# the first error, so nothing ever runs in the repository itself.
deploy:
	rm -rf tmp/ && mkdir tmp && \
	cp -r docs/_build/html/* tmp/. && \
	cp -r .git tmp/. && \
	cd tmp/ && \
	touch .nojekyll && \
	{ git branch -D gh-pages >/dev/null 2>&1 || true; } && \
	git checkout --orphan gh-pages && \
	git add --all && \
	git commit -m 'Update gallery' && \
	git push -f --set-upstream origin gh-pages && \
	cd .. && rm -rf tmp/

clean:
	rm -rf docs/gallery/*/ docs/gallery/*.zip docs/_build/
