# test.py
from utils.blocks_parser import parse_blocks
from utils.nets_parser import parse_nets

if __name__ == "__main__":
    case_idx = 1
    case = {}
    case["filename_nets"] = f"atplace/cases/Case{case_idx}/Case{case_idx}.nets"
    case["filename_blocks"] = f"atplace/cases/Case{case_idx}/Case{case_idx}.blocks"

    nets = parse_nets(case)
    blocks = parse_blocks(case)
    print(nets)
    print(blocks)
    # Add any additional test logic here if needed
    # For example, you could validate the parsed data or check for specific conditions
    # This is a placeholder for further testing logic
    assert nets is not None, "Nets parsing failed"
    assert blocks is not None, "Blocks parsing failed"
    print("Test completed successfully.")