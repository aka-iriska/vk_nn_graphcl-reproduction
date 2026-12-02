from dulina.experiments.base import Experiment

# 5 это значение по умолчанию в arguments.py авторов, а их скрипт запуска go.sh передаёт 3
LAYERS5 = Experiment("5 слоёв GIN вместо 3", config_changes={"num_layers": 5})
