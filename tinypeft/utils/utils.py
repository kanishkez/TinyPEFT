def match_target_modules(name, target_list, mode='contains'):
    if not target_list:
        return False
    last_component = name.split('.')[-1]
    if mode == 'exact':
        return last_component in target_list
    if mode == 'suffix':
        return any((last_component.endswith(target) for target in target_list))
    return any((target in last_component for target in target_list))

def get_parent_module(model, module_name):
    parts = module_name.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return (parent, parts[-1])