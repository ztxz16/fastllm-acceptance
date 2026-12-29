// Exercise the production request parsers without loading CUDA or model weights.
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef TEST_HY4
#include "chat.h"
#else
#include "sampling.h"
#endif

int main() {
    std::cout.precision(17);
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
#ifdef TEST_HY4
            hy::parse(hy::meta::parse(line), {});
            std::cout << "1\n";
#else
            std::string error;
            auto obj = json11::Json::parse(line, error);
            if (!error.empty() || !obj.is_object()) return 2;
            const auto value = ds::repetitionPenalty(obj, 1.1);
            std::cout << value << '\n';
#endif
        } catch (const std::exception &e) {
            std::cout << "error " << e.what() << '\n';
        }
    }
}
