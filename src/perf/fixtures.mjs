import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { check } from '../process.mjs'

function patch(text, start, end, body) {
  const i = text.indexOf(start),
    j = end ? text.indexOf(end, i + start.length) : text.length
  check(i >= 0 && j > i && text.indexOf(start, i + 1) < 0, 'engine fixture changed: ' + start)
  return text.slice(0, i) + body + '\n' + text.slice(j)
}
export async function fixture(t) {
  const path = { fasthy4flash: 'tests/kernels.cu', fastnano: 'tests/micro.cu', fastdsv41: 'tests/grouped.cu', fastmuse: 'tests/gglinear.cpp' }[
    t.engine
  ]
  const part = (name) => readFile(new URL(name + '.inc', import.meta.url), 'utf8')
  let code = (await readFile(join(t.source, path), 'utf8')).replaceAll('\r\n', '\n')
  if (t.engine === 'fastnano') {
    code = patch(
      code,
      '    cudaEvent_t start, end;',
      '    std::vector<BF> result',
      [
        '    std::string id(name);',
        "    std::replace(id.begin(),id.end(),' ','-');",
        '    qa::capture(id.c_str(),s,run);',
      ].join('\n'),
    )
    code = patch(code, '    std::printf("%-24s', '\n}', '')
    code = patch(
      code,
      '#ifdef FASTNANO_SM7X\nstatic void matrix',
      null,
      'int main(){ cudaStream_t s; check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); attention(s); experts(s); check(cudaStreamDestroy(s)); std::puts("QA_DONE"); }',
    )
  } else if (t.engine === 'fasthy4flash') {
    code = patch(code, 'int main(int argc, char **argv)', null, await part('hy4'))
  } else if (t.engine === 'fastmuse') {
    code = patch(code, 'bool checkEmbedding()', null, '}\n' + (await part('muse')))
  } else {
    code = patch(
      code,
      '        const auto *map = direct',
      '    OK(cudaDeviceSynchronize());',
      (await part('dsv')) + '\n    }',
    )
    code = patch(
      code,
      '        for(int i=0;i<hidden;i++)assert(out[r*hidden+i]==dot',
      '    }\n    for(void *p:',
      await part('down'),
    )
    code = patch(
      code,
      'int main(){',
      null,
      'int main()try{for(int r:{4,8,16})check(320,256,6,r,true); std::puts("QA_DONE");}catch(const std::exception& e){std::fprintf(stderr,"%s\\n",e.what());return 1;}',
    )
  }
  return { path, code: '#include "measure.h"\n#include <cstring>\n' + code }
}
