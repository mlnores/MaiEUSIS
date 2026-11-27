NAMES = socratic_ai_research_overview person_centered_ai_research_questions
PDFS = $(addsuffix .pdf,$(NAMES))

.PHONY: all clean
all: $(PDFS)

%.pdf: %.tex
	mkdir -p .build
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.build $<
	cp .build/$@ $@

clean:
	latexmk -c -outdir=.build $(addsuffix .tex,$(NAMES))
