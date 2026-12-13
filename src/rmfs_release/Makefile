CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -fPIC -shared

ENGINE = api.cpp simulation.hpp geometry.hpp assignment.hpp interface.inc phase.inc resources.inc rhcr.inc vacancy.inc
all: libwarehouse_rmfs.so

libwarehouse_rmfs.so: $(ENGINE)
	$(CXX) $(CXXFLAGS) api.cpp -o $@

clean:
	rm -f libwarehouse_rmfs.so libwarehouse_replay.so

# The optional replay library is independent of the platform-default build.
replay: libwarehouse_replay.so

libwarehouse_replay.so: $(ENGINE) replay_shuffle.hpp
	$(CXX) $(CXXFLAGS) -DRMFS_REPLAY_SHUFFLE -ffp-contract=fast api.cpp -o $@

.PHONY: all clean replay
