CXX = g++
CXXFLAGS = -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra
LDLIBS = -lz
NAME = campfire

.PHONY: all
all: $(NAME)

$(NAME): $(NAME).cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

.PHONY: clean
clean:
	$(RM) $(NAME)
