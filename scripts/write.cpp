#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool read_partition_file(const std::string& partition_path,
                         std::vector<std::uint32_t>& page_for_point,
                         std::vector<std::uint32_t>& point_for_page_order,
                         std::vector<std::uint32_t>& block_prefix) {
    std::ifstream in(partition_path, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Failed to open partition file: " << partition_path
                  << std::endl;
        return false;
    }

    std::size_t page_capacity = 0;
    std::size_t num_pages = 0;
    std::size_t num_points = 0;
    in.read(reinterpret_cast<char*>(&page_capacity), sizeof(std::size_t));
    in.read(reinterpret_cast<char*>(&num_pages), sizeof(std::size_t));
    in.read(reinterpret_cast<char*>(&num_points), sizeof(std::size_t));
    if (!in) {
        std::cerr << "Failed to read partition header from: " << partition_path
                  << std::endl;
        return false;
    }

    std::cout << "Loaded partition header: page_capacity=" << page_capacity
              << ", num_pages=" << num_pages
              << ", num_points=" << num_points << std::endl;

    page_for_point.assign(num_points, 0);
    point_for_page_order.assign(num_points, 0);
    block_prefix.assign(num_pages + 1, 0);

    std::uint32_t total_points = 0;
    for (std::uint32_t page_id = 0; page_id < num_pages; ++page_id) {
        block_prefix[page_id] = total_points;
        std::uint32_t page_size = 0;
        in.read(reinterpret_cast<char*>(&page_size), sizeof(std::uint32_t));
        if (!in) {
            std::cerr << "Failed to read page_size for page " << page_id
                      << " from: " << partition_path << std::endl;
            return false;
        }

        if (total_points + page_size > num_points) {
            std::cerr << "Partition file is inconsistent: page " << page_id
                      << " exceeds declared point count." << std::endl;
            return false;
        }

        in.read(reinterpret_cast<char*>(point_for_page_order.data() + total_points),
                std::streamsize(page_size * sizeof(std::uint32_t)));
        if (!in) {
            std::cerr << "Failed to read page membership for page " << page_id
                      << " from: " << partition_path << std::endl;
            return false;
        }

        for (std::uint32_t i = 0; i < page_size; ++i) {
            const std::uint32_t point_id = point_for_page_order[total_points + i];
            if (point_id >= num_points) {
                std::cerr << "Point id " << point_id
                          << " is out of range in partition file." << std::endl;
                return false;
            }
            page_for_point[point_id] = page_id;
        }
        total_points += page_size;
    }
    block_prefix[num_pages] = total_points;

    if (total_points != num_points) {
        std::cerr << "Partition file is inconsistent: expected " << num_points
                  << " points, loaded " << total_points << std::endl;
        return false;
    }

    return true;
}

bool write_binary(const std::string& path,
                  const std::vector<std::uint32_t>& values) {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "Failed to open output file: " << path << std::endl;
        return false;
    }
    out.write(reinterpret_cast<const char*>(values.data()),
              std::streamsize(values.size() * sizeof(std::uint32_t)));
    if (!out) {
        std::cerr << "Failed to write output file: " << path << std::endl;
        return false;
    }
    return true;
}

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0
        << " <_partition.bin> <starlingIndex.bin> <starlingResverIndex.bin> "
           "<starlingBlockPrefix.bin>\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string partition_path = argv[1];
    const std::string starling_index_path = argv[2];
    const std::string starling_resver_path = argv[3];
    const std::string block_prefix_path = argv[4];

    std::vector<std::uint32_t> page_for_point;
    std::vector<std::uint32_t> point_for_page_order;
    std::vector<std::uint32_t> block_prefix;
    if (!read_partition_file(partition_path, page_for_point,
                             point_for_page_order, block_prefix)) {
        return 1;
    }

    if (!write_binary(starling_index_path, page_for_point) ||
        !write_binary(starling_resver_path, point_for_page_order) ||
        !write_binary(block_prefix_path, block_prefix)) {
        return 1;
    }

    std::cout << "Generated:\n"
              << "  " << starling_index_path << "\n"
              << "  " << starling_resver_path << "\n"
              << "  " << block_prefix_path << std::endl;
    return 0;
}
