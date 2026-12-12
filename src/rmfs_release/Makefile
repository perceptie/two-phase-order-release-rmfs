CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -fPIC -shared

all: libwarehouse_rmfs.so

libwarehouse_rmfs.so: api.cpp simulation.hpp geometry.hpp assignment.hpp interface.inc phase.inc resources.inc rhcr.inc vacancy.inc
	$(CXX) $(CXXFLAGS) api.cpp -o libwarehouse_rmfs.so

clean:
	rm -f libwarehouse_rmfs.so

.PHONY: all clean
