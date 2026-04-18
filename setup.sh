#!/bin/bash
# ============================================================
# 大语言模型LoRA微调 - 一键部署脚本
# 适用于 AutoDL / 阿里云 / 腾讯云 等GPU算力平台
# ============================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}"
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║      大语言模型 LoRA 微调工具 - 一键部署                    ║"
echo "║                                                             ║"
echo "║  支持 CUDA 12.8 环境 (PyTorch 2.8+)                        ║"
echo "║  支持 Qwen2-1.5B, Llama-3, Mistral 等小参数量模型          ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

print_step() {
    echo -e "\n${GREEN}[步骤 $1] $2${NC}"
}

print_warning() {
    echo -e "\n${YELLOW}[警告] $1${NC}"
}

print_error() {
    echo -e "\n${RED}[错误] $1${NC}"
}

check_cuda() {
    print_step "0" "检查CUDA环境..."
    
    if command -v nvcc &> /dev/null; then
        CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
        echo -e "CUDA 版本: ${GREEN}$CUDA_VERSION${NC}"
    else
        print_warning "nvcc 未找到，检查 nvidia-smi..."
        if command -v nvidia-smi &> /dev/null; then
            nvidia-smi
        else
            print_error "未检测到CUDA环境！请确保在GPU实例上运行此脚本。"
            exit 1
        fi
    fi
    
    if python3 -c "import torch; print(torch.cuda.is_available())" 2>/dev/null; then
        TORCH_CUDA=$(python3 -c "import torch; print(torch.cuda.is_available())" 2>/dev/null)
        if [ "$TORCH_CUDA" = "True" ]; then
            echo -e "PyTorch CUDA 可用: ${GREEN}是${NC}"
        else
            echo -e "PyTorch CUDA 可用: ${RED}否${NC}"
        fi
    fi
}

install_dependencies() {
    print_step "1" "安装Python依赖..."
    
    if [ ! -f "requirements.txt" ]; then
        print_error "未找到 requirements.txt 文件！"
        exit 1
    fi
    
    echo "升级 pip..."
    pip3 install --upgrade pip
    
    echo "安装基础依赖..."
    pip3 install pyyaml tqdm faker pandas numpy
    
    echo "安装 PyTorch (CUDA 12.8 兼容版本)..."
    echo "注意: PyTorch 2.8+ 使用 cu124 索引，兼容 CUDA 12.8"
    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    
    echo "安装 Transformers 相关库..."
    pip3 install transformers accelerate peft datasets trl
    
    echo "安装 bitsandbytes (4-bit量化)..."
    pip3 install bitsandbytes
    
    echo "检查依赖安装情况..."
    python3 -c "
import torch
import transformers
import peft
import bitsandbytes
import datasets

print(f'PyTorch: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
print(f'Transformers: {transformers.__version__}')
print(f'PEFT: {peft.__version__}')
print(f'BitsAndBytes: {bitsandbytes.__version__}')
print(f'Datasets: {datasets.__version__}')
"
    
    echo -e "${GREEN}依赖安装完成！${NC}"
}

generate_data() {
    print_step "2" "生成训练数据..."
    
    if [ ! -f "generate_data.py" ]; then
        print_error "未找到 generate_data.py 文件！"
        exit 1
    fi
    
    echo "创建数据目录..."
    mkdir -p data
    
    echo "检查是否已有数据..."
    if [ -f "data/train.jsonl" ]; then
        echo -e "${YELLOW}检测到已有数据文件${NC}"
        read -p "是否重新生成数据？(y/n, 默认n): " regenerate
        if [ "$regenerate" != "y" ] && [ "$regenerate" != "Y" ]; then
            echo "跳过数据生成步骤。"
            return
        fi
    fi
    
    echo ""
    echo "请选择数据生成模式："
    echo "1) 自动模式（使用默认配置生成5万条数据）"
    echo "2) 交互式模式（自定义参数）"
    read -p "请选择 (1-2, 默认1): " data_mode
    
    if [ "$data_mode" = "2" ]; then
        echo ""
        python3 generate_data.py --interactive
    else
        echo ""
        echo "使用默认配置生成数据..."
        echo "  - 数据量: 50,000 条"
        echo "  - 格式: 混合格式 (Alpaca + ShareGPT)"
        echo "  - 验证集: 10% (5,000 条)"
        echo ""
        
        python3 generate_data.py --count 50000 --format mixed --val-split 0.1
    fi
    
    echo -e "${GREEN}数据生成完成！${NC}"
}

start_training() {
    print_step "3" "开始模型微调..."
    
    if [ ! -f "train.py" ]; then
        print_error "未找到 train.py 文件！"
        exit 1
    fi
    
    if [ ! -f "data/train.jsonl" ]; then
        print_error "未找到训练数据！请先生成数据。"
        exit 1
    fi
    
    echo ""
    echo "请选择训练模式："
    echo "1) 自动模式（使用config.yaml配置）"
    echo "2) 交互式模式（逐步引导）"
    read -p "请选择 (1-2, 默认2): " train_mode
    
    echo ""
    if [ "$train_mode" = "1" ]; then
        echo "使用配置文件进行训练..."
        python3 train.py
    else
        echo "进入交互式训练模式..."
        python3 train.py --interactive
    fi
    
    echo -e "${GREEN}训练完成！${NC}"
}

run_inference() {
    print_step "4" "模型推理测试..."
    
    if [ ! -f "inference.py" ]; then
        print_error "未找到 inference.py 文件！"
        exit 1
    fi
    
    echo ""
    echo "选择推理模式："
    echo "1) 对话模式（连续多轮对话）"
    echo "2) 单次测试"
    read -p "请选择 (1-2, 默认1): " infer_mode
    
    echo ""
    if [ "$infer_mode" = "2" ]; then
        python3 inference.py --interactive
    else
        python3 inference.py --chat --interactive
    fi
}

show_menu() {
    echo ""
    echo "╔═══════════════════════════════════════════════════════════╗"
    echo "║                        主菜单                               ║"
    echo "╠═══════════════════════════════════════════════════════════╣"
    echo "║  1. 检查CUDA环境                                           ║"
    echo "║  2. 安装依赖                                                ║"
    echo "║  3. 生成训练数据                                            ║"
    echo "║  4. 开始模型微调                                            ║"
    echo "║  5. 模型推理测试                                            ║"
    echo "║  6. 一键执行全部流程 (安装 -> 生成数据 -> 训练)             ║"
    echo "║  7. 退出                                                    ║"
    echo "╚═══════════════════════════════════════════════════════════╝"
    echo ""
}

interactive_menu() {
    while true; do
        show_menu
        read -p "请选择操作 (1-7): " choice
        
        case $choice in
            1)
                check_cuda
                ;;
            2)
                install_dependencies
                ;;
            3)
                generate_data
                ;;
            4)
                start_training
                ;;
            5)
                run_inference
                ;;
            6)
                echo -e "\n${GREEN}开始一键执行全部流程...${NC}"
                check_cuda
                install_dependencies
                generate_data
                start_training
                echo -e "\n${GREEN}🎉 全部流程执行完成！${NC}"
                ;;
            7)
                echo "再见！"
                exit 0
                ;;
            *)
                print_warning "无效选项，请重新选择。"
                ;;
        esac
    done
}

main() {
    check_cuda
    
    if [ $# -eq 0 ]; then
        echo ""
        echo "使用方式："
        echo "  $0              交互式菜单"
        echo "  $0 --all        一键执行全部流程"
        echo "  $0 --install    仅安装依赖"
        echo "  $0 --data       仅生成数据"
        echo "  $0 --train      仅训练模型"
        echo ""
        interactive_menu
    else
        case "$1" in
            --all|-a)
                check_cuda
                install_dependencies
                generate_data
                start_training
                ;;
            --install|-i)
                install_dependencies
                ;;
            --data|-d)
                generate_data
                ;;
            --train|-t)
                start_training
                ;;
            --infer|-n)
                run_inference
                ;;
            *)
                print_error "未知参数: $1"
                exit 1
                ;;
        esac
    fi
}

main "$@"
