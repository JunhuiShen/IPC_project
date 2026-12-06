#pragma once

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

struct Query {
    std::string id;
    bool edge_edge = false;
    bool rotation = false;
    int moving = 0;
    std::array<std::array<double, 3>, 4> vertices;
    std::array<double, 3> translation;
    std::array<double, 4> quaternion;
};

template <class Method>
int run_queries(int argc, char* argv[], Method evaluate) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " queries.txt results.csv\n";
        return 2;
    }
    std::ifstream input(argv[1]);
    std::ofstream output(argv[2]);
    if (!input || !output) {
        std::cerr << "Could not open the query input or result output.\n";
        return 2;
    }
    output << "id,hit,toi\n" << std::setprecision(17);
    Query query;
    std::string kind, motion;
    int count = 0;
    while (input >> query.id) {
        input >> kind >> motion >> query.moving;
        for (auto& point : query.vertices)
            for (auto& component : point)
                input >> component;
        for (auto& component : query.translation)
            input >> component;
        for (auto& component : query.quaternion)
            input >> component;
        if (!input || (kind != "ee" && kind != "fv")
            || (motion != "rotation" && motion != "translation")
            || (query.moving != 0 && query.moving != 1)) {
            std::cerr << "Invalid query " << query.id << "\n";
            return 2;
        }
        query.edge_edge = kind == "ee";
        query.rotation = motion == "rotation";
        const std::pair<bool, double> result = evaluate(query);
        if (result.first && (!std::isfinite(result.second)
            || result.second < -1e-12 || result.second > 1 + 1e-12)) {
            std::cerr << "Invalid impact time for " << query.id << ": " << result.second << "\n";
            return 1;
        }
        output << query.id << ',' << result.first << ',';
        if (result.first)
            output << result.second;
        output << '\n';
        ++count;
    }
    std::cerr << "Evaluated " << count << " queries.\n";
    return count > 0 && output.good() ? 0 : 1;
}
