"""Exercise the overlay's direct reader without linking an engine or opening a model."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HEADER = Path(__file__).resolve().parents[1] / 'patches/files/src'
COMPILER = shutil.which('cl' if os.name == 'nt' else 'c++')


class LazyReaderTests(unittest.TestCase):
    @unittest.skipUnless(COMPILER, 'run in a C++ developer shell')
    def test_failed_staging_allocation_releases_announced_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'ggml.h').write_text('''
#include <cassert>
#include <cstdint>
#define GGML_ASSERT assert
enum ggml_type { GGML_TYPE_F32 };
using ggml_to_float_t = void (*)(const void *, float *, int64_t);
struct traits { ggml_to_float_t to_float; };
inline traits * ggml_get_type_traits(ggml_type) { return nullptr; }
''', encoding='ascii', newline='\n')
            (root / 'llama-impl.h').write_text('''
#define LLAMA_LOG_WARN(...) ((void)0)
inline const char * format(const char * message, ...) { return message; }
''', encoding='ascii', newline='\n')
            (root / 'reader.cpp').write_text('''
#include "llama-lazy-reader.h"
int main() {
#ifdef _WIN32
    const auto file = INVALID_HANDLE_VALUE;
#else
    const auto file = -1;
#endif
    std::vector<uint8_t> result;
    const int64_t too_wide = result.max_size() / sizeof(float) + 1;
    llama_lazy_reader reader(file, 0, sizeof(float), 1, 1, GGML_TYPE_F32, too_wide);
    const int32_t row = 0;
    reader.pregather_now({row});
    if (reader.take_pregathered(&row, 1, result)) return 1;
    reader.now_thread.join();
    return reader.pre.empty() ? 0 : 2;
}
''', encoding='ascii', newline='\n')
            args = (['/nologo','/EHsc','/std:c++17','/I.',f'/I{HEADER}','reader.cpp'] if os.name == 'nt'
                    else ['-std=c++17','-pthread','-I.',f'-I{HEADER}','reader.cpp','-o','reader'])
            subprocess.run([COMPILER,*args], cwd=root, check=True, timeout=60)
            subprocess.run([root / ('reader.exe' if os.name == 'nt' else 'reader')], cwd=root, check=True, timeout=5)


if __name__ == '__main__':
    unittest.main()
