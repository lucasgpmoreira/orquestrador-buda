#!/usr/bin/env bash
# ============================================================================
# medir_latencia.sh — isola a latência de REDE do processamento do servidor.
# ============================================================================
# Rode no PC LOCAL, com o túnel Tailscale/SSH de pé. Bate N vezes no /interagir
# do gateway e, para cada chamada, compara o tempo total de parede (curl) com o
# tempo de processamento que o servidor reporta em `tempos.total`. A diferença
# é ~= rede + transferência (o que o túnel adiciona).
#
# Uso:  bash scripts/medir_latencia.sh [N]        (padrão N=10)
#       GW=localhost:8080 bash scripts/medir_latencia.sh 20
#
# `tts` fica DESLIGADO de propósito: mede o piso de rede (RTT+overhead), sem o
# peso do WAV. Para ver o custo de transferir o áudio, veja o Roteiro 1c.
# ============================================================================
set -u

GW=${GW:-localhost:8080}
N=${1:-10}
BODY=/tmp/_buda_lat_body.json
PAYLOAD='{"trigger":"gaze","tts":{"enabled":false}}'

echo "Medindo $N chamadas a http://$GW/interagir (tts off)..."
printf "%-4s %-12s %-12s %-12s\n" "#" "parede(s)" "servidor(s)" "rede(s)"

soma=0
for i in $(seq 1 "$N"); do
  parede=$(curl -s -o "$BODY" -w "%{time_total}" -X POST "http://$GW/interagir" \
    -H 'Content-Type: application/json' -d "$PAYLOAD")
  serv=$(python3 -c "import json;print(json.load(open('$BODY'))['tempos']['total'])" 2>/dev/null || echo "erro")
  if [ "$serv" = "erro" ]; then
    printf "%-4s %-12s %-12s %-12s\n" "$i" "$parede" "-" "(sem resposta valida)"
    continue
  fi
  rede=$(python3 -c "print(round($parede-$serv,3))")
  soma=$(python3 -c "print(round($soma+$rede,3))")
  printf "%-4s %-12s %-12s %-12s\n" "$i" "$parede" "$serv" "$rede"
done

echo "---"
python3 -c "print('rede media (s):', round($soma/$N,3))"
echo "Regra de bolso: < 0.3s = excelente (rota direta) | 0.3-1s = ok | >1s ou muito"
echo "variavel = provavel DERP/rede ruim (troque para 4G/5G proprio; ver TESTES.md 1a)."
