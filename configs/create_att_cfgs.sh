#!/bin/sh

start="$1"
end="$2"

for i in $(seq "$start" "$end"); do
    printf "extends: main\n\nmodel: attention_residual_unified_v%s\n" "$i" \
        > "attention_residual_unified_v${i}.yaml"
done
