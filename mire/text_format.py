from .types_utils import Instance

def get_background(ins: Instance) -> str:
    if ins.task == "ER":
        return "This is an entity resolution task. You need to judge whether two entity descriptions refer to the same entity."
    if ins.task == "EL":
        return "This is an entity linking task. You need to judge whether a piece of text is related to the given entity."
    if ins.task == "EA":
        return "This is an entity aligment task. You need to judge whether two KG-entities are the same real-world object."
    return ""

def get_task_desc(ins: Instance) -> str:
    if ins.task == "ER":
        return "Do the two following entity descriptions refer to the same entity? Tell me yes or no."
    if ins.task == "EL":
        return "Is the text related to the given entity? Tell me yes or no."
    if ins.task == "EA":
        return "Are the two following KG-entities the same real-world object? Tell me yes or no."
    return ""

def std_instance(ins: Instance) -> str:
    if ins.task == "ER":
        return f"Entity1: {ins.pair1}\nEntity2: {ins.pair2}"
    if ins.task == "EL":
        return f"Entity: {ins.pair1}\n Text:{ins.pair2}"
    if ins.task == "EA":
        return f" {ins.pair1}\nEntity2: {ins.pair2}"
    return f"{ins.pair1}\n{ins.pair2}"
