use materialcraft_core::{BaseParameters, CanvasAnnotations, FunctionGraph, Node, PatternGraph, Value};

fn function_structure(graph: &FunctionGraph) -> Result<(), String> {
    function_numbers(graph)?;
    materialcraft_nodes::function::node_types(graph)?;
    if graph.output.is_some() && materialcraft_nodes::function::output_node(graph).is_none() {
        return Err("Dot nodes cannot be function outputs".into());
    }

    Ok(())
}

/// Checks function node positions, annotations, and choice constants.
fn function_numbers(graph: &FunctionGraph) -> Result<(), String> {
    // SBS stores function choice constants as signed integers
    if graph.nodes.iter().any(|node| matches!(node.value, Some(Value::Enum(index)) if i32::try_from(index).is_err())) {
        return Err("function choice constant exceeds the signed 32-bit integer range".into());
    }

    if !graph.nodes.iter().all(|node| all_finite(&node.pos)) {
        return Err("function node positions must be finite".into());
    }

    annotation_numbers(&graph.annotations)
}

pub(crate) fn pattern(graph: &PatternGraph) -> Result<(), String> {
    pattern_structure(graph)?;
    values(graph.nodes.iter().flat_map(|node| node.parameters.values()))
}

pub(crate) fn function(graph: &FunctionGraph) -> Result<(), String> {
    function_structure(graph)?;
    values(graph.nodes.iter().filter_map(|node| node.value.as_ref()))
}

pub(crate) fn value(value: &Value) -> Result<(), String> {
    values(std::iter::once(value))
}

/// Checks the numbers of copied `nodes` without judging the structure of their graphs, which an open document may hold
/// unfinished.
pub(crate) fn copied_numbers(nodes: &[Node]) -> Result<(), String> {
    let mut pending = Vec::new();
    for node in nodes {
        if !all_finite(&node.pos) {
            return Err("node positions must be finite".into());
        }

        let pixel_size = node.base.pixel_size;
        if !all_finite(&pixel_size) || pixel_size.iter().any(|component| component.abs() > BaseParameters::MAX_PIXEL_SIZE) {
            return Err(format!("pixel size components must be finite and between -{0} and {0}", BaseParameters::MAX_PIXEL_SIZE));
        }

        for function in node.functions.values().chain(node.base.functions.values()) {
            function_numbers(function)?;
            pending.extend(function.nodes.iter().filter_map(|node| node.value.as_ref()));
        }
        pending.extend(node.params.values());
    }

    while let Some(value) = pending.pop() {
        match value {
            Value::Function(graph) => function_numbers(graph)?,
            Value::PatternGraph(graph) => pattern_numbers(graph)?,
            _ => finite(value)?,
        }

        push_nested(value, &mut pending);
    }
    Ok(())
}

fn values<'a>(values: impl Iterator<Item = &'a Value>) -> Result<(), String> {
    // Nested graph values are checked without recursive traversal
    let mut pending: Vec<_> = values.collect();
    while let Some(value) = pending.pop() {
        match value {
            Value::Curve(curve) if curve.points.len() > 4096 => return Err("A curve supports up to 4096 points".into()),
            Value::Gradient(gradient) if gradient.keys.len() > 4096 => return Err("A gradient supports up to 4096 stops".into()),
            Value::Function(graph) => function_structure(graph)?,
            Value::PatternGraph(graph) => pattern_structure(graph)?,
            _ => finite(value)?,
        }

        push_nested(value, &mut pending);
    }
    Ok(())
}

fn push_nested<'a>(value: &'a Value, pending: &mut Vec<&'a Value>) {
    match value {
        Value::Function(graph) => pending.extend(graph.nodes.iter().filter_map(|node| node.value.as_ref())),
        Value::PatternGraph(graph) => pending.extend(graph.nodes.iter().flat_map(|node| node.parameters.values())),
        _ => {}
    }
}

pub(crate) fn all_finite(numbers: &[f32]) -> bool {
    numbers.iter().all(|number| number.is_finite())
}

/// Deserializing a number too large for an `f32` gives infinity, which SBS files cannot store.
fn finite(value: &Value) -> Result<(), String> {
    let valid = match value {
        Value::Curve(curve) => {
            curve.points.iter().all(|point| all_finite(&[point.x, point.y]) && [point.left, point.right].iter().flatten().all(|handle| all_finite(handle)))
        }
        Value::Gradient(gradient) => gradient.keys.iter().all(|key| all_finite(&[key.pos, key.midpoint]) && all_finite(&key.color)),
        _ => value.as_vec4().is_none_or(|components| all_finite(&components)),
    };
    if valid { Ok(()) } else { Err(format!("{} values must be finite", value.type_name())) }
}

fn pattern_structure(graph: &PatternGraph) -> Result<(), String> {
    graph.validate()?;
    pattern_numbers(graph)
}

/// The numbers a pattern keeps outside its node parameters.
fn pattern_numbers(graph: &PatternGraph) -> Result<(), String> {
    if !graph.nodes.iter().all(|node| all_finite(&node.position)) {
        return Err("pattern node positions must be finite".into());
    }

    annotation_numbers(&graph.annotations)
}

/// Whether a linear frame color stays finite in sRGB, the form SBS files store.
pub(crate) fn storable_color([red, green, blue, alpha]: [f32; 4]) -> bool {
    alpha.is_finite() && all_finite(&[red, green, blue].map(materialcraft_core::linear_to_srgb))
}

/// Whether the position, the size and the far edges of a rectangle are finite.
pub(crate) fn finite_rect([x, y, width, height]: [f32; 4]) -> bool {
    (x + width).is_finite() && (y + height).is_finite()
}

fn annotation_numbers(annotations: &CanvasAnnotations) -> Result<(), String> {
    let valid = annotations.frames.iter().all(|frame| finite_rect(frame.rect) && storable_color(frame.color))
        && annotations.comments.iter().all(|comment| all_finite(&comment.pos) && all_finite(&comment.size))
        && annotations.pins.iter().all(|pin| all_finite(&pin.pos));
    if valid { Ok(()) } else { Err("frame, comment and pin numbers must be finite".into()) }
}
