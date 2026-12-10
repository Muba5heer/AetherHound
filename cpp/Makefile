CXX ?= g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fPIC -fvisibility=hidden
UNAME_S := $(shell uname -s 2>/dev/null)

ifeq ($(OS),Windows_NT)
    TARGET := aether_dsp.dll
    LDFLAGS := -shared
else ifeq ($(UNAME_S),Darwin)
    TARGET := libaether_dsp.dylib
    LDFLAGS := -shared
else
    TARGET := libaether_dsp.so
    LDFLAGS := -shared
endif

all: $(TARGET)

$(TARGET): dsp_fast.cpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f aether_dsp.dll libaether_dsp.so libaether_dsp.dylib
