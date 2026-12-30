// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace cwsr {
namespace {
int positive(const std::string& s, const char* flag) {
  size_t n = 0; long v = 0;
  try { v = std::stol(s, &n); } catch (...) { throw std::invalid_argument(std::string(flag)+" requires an integer"); }
  if (n != s.size() || v <= 0 || v > 1000000) throw std::invalid_argument(std::string(flag)+" out of range");
  return static_cast<int>(v);
}
uint64_t hex64(const std::string& s) { return std::stoull(s, nullptr, 16); }
std::map<std::string,long long> properties(const std::filesystem::path& p) {
  std::ifstream f(p); std::map<std::string,long long> out; std::string k; long long v;
  while (f >> k >> v) out[k] = v;
  return out;
}
}
Options parse_options(int argc, char** argv) {
  Options o;
  for (int i=1;i<argc;i++) {
    std::string a=argv[i];
    auto val=[&](){ if (++i>=argc) throw std::invalid_argument(a+" needs a value"); return std::string(argv[i]); };
    if(a=="--gpu-count") o.gpu_count=positive(val(),a.c_str());
    else if(a=="--duration-sec") o.duration_sec=positive(val(),a.c_str());
    else if(a=="--iterations") o.iterations=positive(val(),a.c_str());
    else if(a=="--queues-per-node") o.queues_per_node=positive(val(),a.c_str());
    else if(a=="--preempt-hz") o.preempt_hz=positive(val(),a.c_str());
    else if(a=="--seed") o.seed=std::stoull(val());
    else if(a=="--log-dir") o.log_dir=val();
    else if(a=="--report") o.report=val();
    else if(a=="--qualify") o.qualify=true;
    else if(a=="--allow-skip") o.allow_skip=true;
    else if(a=="--apply-partition") o.apply_partition=true;
    else if(a=="--restore-partition") o.restore_partition=true;
    else if(a=="--allow-destructive") o.allow_destructive=true;
    else if(a=="--help"||a=="-h") { print_help(argv[0]); std::exit(0); }
    else throw std::invalid_argument("unknown option: "+a);
  }
  if(o.gpu_count && o.gpu_count!=1 && o.gpu_count!=4) throw std::invalid_argument("--gpu-count must be 1 or 4");
  if(o.log_dir.string().find("..")!=std::string::npos) throw std::invalid_argument("--log-dir must not contain ..");
  if(o.report.empty()) o.report=o.log_dir/"report.json";
  return o;
}
void print_help(const char* e) {
  std::cout<<"Usage: "<<e<<" [--gpu-count 1|4] [--duration-sec N] [--iterations N]\n"
           <<"  [--queues-per-node N] [--preempt-hz N] [--seed N] [--log-dir PATH]\n"
           <<"  [--report PATH] [--qualify] [--allow-skip] [--apply-partition]\n"
           <<"  [--restore-partition] [--allow-destructive]\n";
}
std::vector<Node> read_nodes() {
  std::vector<Node> out; const auto base=std::filesystem::path("/sys/class/kfd/kfd/topology/nodes");
  if(!std::filesystem::exists(base)) return out;
  for(const auto& e:std::filesystem::directory_iterator(base)) {
    if(!e.is_directory()) continue;
    auto p=properties(e.path()/"properties");
    if(p["simd_count"]==0) continue;
    Node n; n.node_id=std::stoi(e.path().filename()); n.num_xcc=static_cast<int>(p["num_xcc"]);
    n.drm_minor=static_cast<int>(p["drm_render_minor"]); n.gfx=static_cast<int>(p["gfx_target_version"]);
    n.cu_count=p["simd_per_cu"]?static_cast<int>(p["simd_count"]/p["simd_per_cu"]):0;
    std::ifstream gf(e.path()/"gpu_id"); gf>>n.gpu_id; out.push_back(n);
  }
  std::sort(out.begin(),out.end(),[](auto&a,auto&b){return a.node_id<b.node_id;}); return out;
}
std::string current_partition() {
  for(const auto& e:std::filesystem::directory_iterator("/sys/class/drm")) {
    auto p=e.path()/"device/current_compute_partition";
    if(std::filesystem::exists(p)) { std::ifstream f(p); std::string s; f>>s; if(!s.empty()) return s; }
  }
  return "UNKNOWN";
}
std::string read_file(const std::filesystem::path& p) {
  std::ifstream f(p,std::ios::binary); if(!f) throw std::runtime_error("cannot read "+p.string());
  return {std::istreambuf_iterator<char>(f),{}};
}
void write_file(const std::filesystem::path& p,const std::string& s) {
  std::filesystem::create_directories(p.parent_path()); std::ofstream f(p);
  if(!f) throw std::runtime_error("cannot write "+p.string()); f<<s;
}
std::string shell_quote_json(const std::string& s) {
  std::ostringstream o; for(char c:s){ if(c=='"'||c=='\\')o<<'\\'; if(c=='\n')o<<"\n"; else o<<c; } return o.str();
}
std::vector<MqdImage> parse_mqds(const std::string& text,int pid,uint64_t target) {
  std::istringstream in(text); std::string line; bool proc=false,dev=false; uint64_t gpu=0;
  std::map<uint64_t,uint32_t> words; std::vector<MqdImage> out;
  auto flush=[&](){
    if(words.empty()||!dev) return;
    auto w=[&](uint64_t off){auto it=words.find(off);return it==words.end()?0u:it->second;};
    MqdImage m; m.gpu_id=gpu; m.ctx_base=(uint64_t(w(0x2b0))<<32)|w(0x2ac);
    m.stack_offset=w(0x2b8);m.stack_size=w(0x2bc);
    m.save_start=(uint64_t(w(0x4b4))<<32)|w(0x4b0);m.save_end=(uint64_t(w(0x4bc))<<32)|w(0x4b8);
    m.restore_start=(uint64_t(w(0x4c4))<<32)|w(0x4c0);m.restore_end=(uint64_t(w(0x4cc))<<32)|w(0x4c8);
    out.push_back(m);words.clear();
  };
  std::regex ph(R"(^Process ([0-9]+) PASID)"), dh(R"(^  Compute queue on device ([0-9a-fA-F]+))");
  std::regex dl(R"(^\s*([0-9a-fA-F]{8}):\s*(.*)$)"); std::smatch m;
  while(std::getline(in,line)) {
    if(std::regex_search(line,m,ph)){flush();proc=std::stoi(m[1])==pid;dev=false;continue;}
    if(proc&&std::regex_search(line,m,dh)){flush();gpu=hex64(m[1]);dev=(target==0||gpu==target);continue;}
    if(proc&&dev&&std::regex_search(line,m,dl)){
      uint64_t off=hex64(m[1]); if(off==0&&!words.empty())flush();
      std::istringstream ws(m[2]);std::string x;int i=0;while(ws>>x)words[off+4*i++]=static_cast<uint32_t>(hex64(x));
    }
  } flush(); return out;
}
int finish(const Options&o,const std::string&t,const std::string&r,int code,
           const std::vector<Check>&cs,const std::vector<std::string>&blocked,bool print_summary){
  std::filesystem::create_directories(o.log_dir);std::ostringstream j;
  j<<"{\n  \"test\": \""<<shell_quote_json(t)<<"\",\n  \"result\": \""<<r
   <<"\",\n  \"exit_code\": "<<code<<",\n  \"checks\": [";
  for(size_t i=0;i<cs.size();++i){if(i)j<<",";j<<"\n    {\"name\":\""<<shell_quote_json(cs[i].name)
    <<"\",\"pass\":"<<(cs[i].pass?"true":"false")<<",\"detail\":\""<<shell_quote_json(cs[i].detail)<<"\"}";}
  j<<"\n  ],\n  \"blocked_manual\": [";for(size_t i=0;i<blocked.size();++i){if(i)j<<",";j<<"\""<<shell_quote_json(blocked[i])<<"\"";}
  j<<"]\n}\n";write_file(o.report,j.str());
  if(!print_summary)return code;
  std::ostringstream body;
  body<<"  "<<t<<"\n";
  body<<"  Platform check | Result: "<<r<<" | Exit: "<<code<<"\n\n";
  body<<"[1] PREFLIGHT\n";
  if(cs.empty())body<<"  No checks recorded.\n";
  for(const auto&c:cs)body<<"  * "<<c.name<<" : "<<(c.pass?"[PASS]":"[FAIL]")<<" ("<<c.detail<<")\n";
  for(const auto&b:blocked)body<<"  * Blocked manual     : [INFO] "<<b<<"\n";
  std::string status=r=="pass"?"[PASS]":r=="skip"?"[SKIP]":"[FAIL]";
  body<<"\n  OVERALL STATUS: "<<status<<" (Exit Code: "<<code<<")\n";
  body<<"  Artifacts saved to: "<<o.log_dir.string()<<"/\n";
  std::string text=body.str();
  size_t width=80;
  for(size_t start=0;start<text.size();){
    size_t end=text.find('\n',start);
    if(end==std::string::npos)end=text.size();
    width=std::max(width,end-start);
    start=end+(end<text.size()?1:0);
  }
  std::string bar(width,'='), dash(width,'-');
  std::ostringstream framed;
  std::istringstream lines(text);
  std::string line;
  bool first=true, header=true;
  while(std::getline(lines,line)){
    if(first){framed<<bar<<"\n"<<line<<"\n"<<bar<<"\n";first=false;continue;}
    if(header&&line.empty()){framed<<dash<<"\n";header=false;continue;}
    if(line.rfind("  OVERALL STATUS:",0)==0)framed<<bar<<"\n";
    framed<<line<<"\n";
  }
  framed<<bar<<"\n";
  std::cout<<framed.str()<<std::flush;
  return code;
}
}
