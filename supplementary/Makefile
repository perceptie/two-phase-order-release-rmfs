LATEX = pdflatex -interaction=nonstopmode -halt-on-error
.PHONY: all clean
all: Online_Supplement.pdf

Online_Supplement.pdf: $(wildcard *.tex) $(wildcard ../figures/pdf/figS*.pdf)
	$(LATEX) -jobname=Online_Supplement online_supplement
	$(LATEX) -jobname=Online_Supplement online_supplement
	$(LATEX) -jobname=Online_Supplement online_supplement

clean:
	rm -f Online_Supplement.aux Online_Supplement.log Online_Supplement.out Online_Supplement.spl
