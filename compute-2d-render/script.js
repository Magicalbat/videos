
const TILE_SIZE = 16;

const TAG_CIRCLE = 1;
const TAG_RECT = 2;

async function loadText(url) {
  const response = await fetch(url);
  return await response.text();
}

let objectIdCounter = 0;

function encodeCircle(packedDrawUint32s, offset, newObject, x, y, r, col) {
  const packedDrawFloats = new Float32Array(packedDrawUint32s.buffer);

  if (offset + 5 < packedDrawUint32s.length) {
    if (newObject) { objectIdCounter++ };

    packedDrawUint32s[offset + 0] = (objectIdCounter << 8) | TAG_CIRCLE;
    packedDrawFloats[offset + 1] = x;
    packedDrawFloats[offset + 2] = y;
    packedDrawFloats[offset + 3] = r;
    packedDrawUint32s[offset + 4] = col;
  }

  return offset + 5;
}

function encodeRect(packedDrawUint32s, offset, newObject, x, y, w, h, r, col) {
  const packedDrawFloats = new Float32Array(packedDrawUint32s.buffer);

  if (offset + 7 < packedDrawUint32s.length) {
    if (newObject) { objectIdCounter++ };

    packedDrawUint32s[offset + 0] = (objectIdCounter << 8) | TAG_RECT;
    packedDrawFloats[offset + 1] = x;
    packedDrawFloats[offset + 2] = y;
    packedDrawFloats[offset + 3] = w;
    packedDrawFloats[offset + 4] = h;
    packedDrawFloats[offset + 5] = r;
    packedDrawUint32s[offset + 6] = col;
  }

  return offset + 7;
}

(async () => {
  const canvas = document.querySelector("canvas");

  if (!navigator.gpu) {
    console.error("WebGPU not supported");
  }

  const adapter = await navigator.gpu.requestAdapter();

  const device = await adapter.requestDevice({
    requiredFeatures: [ "bgra8unorm-storage" ],
  });

  const ctx = canvas.getContext("webgpu");

  ctx.configure({
    device: device,
    format: "bgra8unorm",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.STORAGE_BINDING,
  });

  const packedDrawCapacity = 64 << 10;
  const drawIndexCapacity = 64 << 10;
  const packedDraw = new Uint32Array(packedDrawCapacity);

  const numTilesX = Math.ceil(canvas.width / TILE_SIZE);
  const numTilesY = Math.ceil(canvas.height / TILE_SIZE);
  const numTiles = numTilesX * numTilesY;

  const buffers = {
    uniforms: device.createBuffer({
      size: 4 * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }),
    globals: device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }),
    packedDraw: device.createBuffer({
      size: 4 * packedDrawCapacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }),
    tileCounts: device.createBuffer({
      size: 4 * numTiles,
      usage: GPUBufferUsage.STORAGE,
    }),
    tileOffsets: device.createBuffer({
      size: 4 * numTiles,
      usage: GPUBufferUsage.STORAGE,
    }),
    tileDrawIndices: device.createBuffer({
      size: 4 * drawIndexCapacity,
      usage: GPUBufferUsage.STORAGE,
    }),
  };

  const gatherPipeline = device.createComputePipeline({
    layout: "auto",
    compute: {
      module: device.createShaderModule({
        code: await loadText("gather.wgsl"),
      }),
      entryPoint: "gather",
    }
  });


  const rasterPipeline = device.createComputePipeline({
    layout: "auto",
    compute: {
      module: device.createShaderModule({
        code: await loadText("fine.wgsl"),
      }),
      entryPoint: "fine_raster",
    }
  });

  const strokes = [];

  const render = () => {
    let written = 0;
    objectIdCounter = 0;

    for (const stroke of strokes) {
      for (let i = 0; i < stroke.length; i++) {
        const newObject = i == 0;

        written = encodeCircle(
          packedDraw, written, newObject,
          stroke[i].x, stroke[i].y, 10,
          0xffff0080,
        );
      }
    }

    const uniforms = new Uint32Array([
      canvas.width, canvas.height, written, drawIndexCapacity,
    ]);

    device.queue.writeBuffer(buffers.uniforms, 0, uniforms);
    device.queue.writeBuffer(buffers.packedDraw, 0, packedDraw, 0, written);

    const gatherBindGroup = device.createBindGroup({
      layout: gatherPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: buffers.uniforms },
        { binding: 1, resource: buffers.globals },
        { binding: 2, resource: buffers.packedDraw },
        { binding: 3, resource: buffers.tileCounts },
        { binding: 4, resource: buffers.tileOffsets },
        { binding: 5, resource: buffers.tileDrawIndices },
      ],
    });

    const rasterBindGroup = device.createBindGroup({
      layout: rasterPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: buffers.uniforms },
        { binding: 1, resource: buffers.packedDraw },
        { binding: 2, resource: buffers.tileCounts },
        { binding: 3, resource: buffers.tileOffsets },
        { binding: 4, resource: buffers.tileDrawIndices },
        { binding: 5, resource: ctx.getCurrentTexture().createView() },
      ],
    });

    const encoder = device.createCommandEncoder();

    encoder.clearBuffer(buffers.globals);

    const pass = encoder.beginComputePass();

    pass.setBindGroup(0, gatherBindGroup);
    pass.setPipeline(gatherPipeline);
    pass.dispatchWorkgroups(
      Math.ceil(numTilesX / 16),
      Math.ceil(numTilesY / 16),
    );

    pass.setBindGroup(0, rasterBindGroup);
    pass.setPipeline(rasterPipeline);
    pass.dispatchWorkgroups(numTilesX, numTilesY);

    pass.end();

    const cmdBuffer = encoder.finish();
    device.queue.submit([cmdBuffer]);

    requestAnimationFrame(render);
  };

  requestAnimationFrame(render);

  canvas.onmousedown = () => {
    strokes.push([]);
  }

  canvas.onmousemove = (e) => {
    if (e.buttons & 1) {
      strokes[strokes.length-1].push({
        x: e.offsetX,
        y: e.offsetY
      });
    }
  };
})();


