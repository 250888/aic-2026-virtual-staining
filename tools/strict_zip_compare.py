"""CPU comparison only. No inference, deletion, model selection or submission."""
import argparse,hashlib,json,stat,zipfile
from pathlib import Path,PurePosixPath
def members(path):
    result={}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name=info.filename;p=PurePosixPath(name)
            assert name and not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in name,'Unsafe path'
            assert name not in result,'Duplicate member: '+name
            assert not stat.S_ISLNK((info.external_attr>>16)&0xffff),'Link member'
            h=hashlib.sha256()
            with archive.open(info) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            result[name]={'sha256':h.hexdigest(),'bytes':info.file_size,'directory':info.is_dir()}
    return result
def compare(reference,reproduced):
    a,b=members(reference),members(reproduced)
    missing=sorted(set(a)-set(b));extra=sorted(set(b)-set(a))
    changed=sorted(n for n in set(a)&set(b) if a[n]['sha256']!=b[n]['sha256'] or a[n]['directory']!=b[n]['directory'])
    exact=hashlib.sha256(Path(reference).read_bytes()).hexdigest()==hashlib.sha256(Path(reproduced).read_bytes()).hexdigest()
    return {'reference':str(reference),'reproduced':str(reproduced),'archive_bytes_identical':exact,
        'reference_members':len(a),'reproduced_members':len(b),'missing_members':missing,'extra_members':extra,
        'changed_member_file_bytes':changed,'all_member_contents_identical':not missing and not extra and not changed,
        'note':'Different ZIP metadata can change archive SHA. Changed image file bytes alone do not establish changed pixels, wrong seed or misconduct.',
        'no_model_inference_or_TestGT_used':True}
def main():
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('reproduced');p.add_argument('--out')
    args=p.parse_args();result=compare(args.reference,args.reproduced);text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.out:
        with Path(args.out).open('x',encoding='utf-8') as output:output.write(text+'\n')
    print(text)
    return 0 if result['all_member_contents_identical'] else 1
if __name__=='__main__':raise SystemExit(main())
