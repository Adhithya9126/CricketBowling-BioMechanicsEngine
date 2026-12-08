# Contributing

Contributions are welcome! Please follow these guidelines to keep the C++ and Python biomechanics engines aligned:

1. **Algorithm Parity**: Any change to angle calculation, letterboxing, tracking, or ICC threshold logic in `src/biomechanics.hpp` should be mirrored in `python/bowler_engine.py` (and vice versa).
2. **Tests**: Add or update unit tests in both `tests/test_biomechanics.cpp` and `tests/test_engine.py`.
3. **Run Checks Locally**:
   - Python: `pytest -v`
   - C++: `cmake -B build -DBUILD_TESTING=ON && cmake --build build -j && ctest --test-dir build --output-on-failure`
4. **Keep Binary Assets Out of Git**: Never commit `.mp4`, `.ogv`, `.pt`, `.onnx`, or build directories.
