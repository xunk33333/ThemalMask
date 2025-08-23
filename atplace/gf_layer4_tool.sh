python gf_layer4_tool.py auto \
  --data ./dataset/Case1 \
  --amb 45 --M 64 --ridge 1e-3 \
  --train 1-10 --val 11-20 --test 11-20 \
  --ptrace_sid 1 \
  --kern_out ./tmp/auto_G_layer4.npz \
  --figdir ./tmp \
  --pad_mode reflect --pad_pixels 32

