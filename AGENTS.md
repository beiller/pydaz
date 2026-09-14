A project that will convert daz JSON based files into GLTF format files
applying layers of morphs / animations to get to the final form and pose
enabled textures

1) Use clean code, minimal comments.
2) Minimal thinking, bias towards action.
3) The JSON files are large, use scripts to parse keys, avoid reading values directly, they can be VERY large (MB of vertex data for example)

Daz files have an "animate everything" philosophy, sometimes texture presets are animations, poses as well.

When you are investigating data, avoid outputting large amounts of data. Try to avoid writing floating point numbers to big decimal places, or avoid reading a LOT of floating point numbers.

Read test scripts if you are about to run them - ensure they round floating points to the required decimal place EG. 3. Daz units are CM I believe, blender units will be in M (meters).
Also do not output large amounts of text in your debugging output, only what is required, if you see a script that outputs a lot of text, try and minimize it (if it is a temporary script)

The code is split now into a few modules.

daz_schema - json schemas
conform - tools for morphing a conforming mesh to fit the newly transformed base character mesh
daz_state - intermediary data state that holds the daz state, ready for exporting
iray_material - tools to configure the materials, utilize daz iray model only
gltf_min - export to a gltf file

When an opportunity arizes to decouple things further and move towards the structures above, you should do so.

# Daz Tips
SubDRenderLevel - we will not implement this so don't pay much attention to it.
No heuristic functions - unless explicitly asked. Trace through the data to find the relevant details you need to determine object links, parents, types, etc.

