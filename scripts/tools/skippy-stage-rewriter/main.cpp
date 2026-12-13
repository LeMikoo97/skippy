#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Lex/Lexer.h"
#include "clang/Tooling/CommonOptionsParser.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using clang::ASTContext;
using clang::ArraySubscriptExpr;
using clang::BinaryOperator;
using clang::CallExpr;
using clang::CompoundStmt;
using clang::ContinueStmt;
using clang::CXXConstructorDecl;
using clang::DeclRefExpr;
using clang::DeclStmt;
using clang::Expr;
using clang::ForStmt;
using clang::FunctionDecl;
using clang::IfStmt;
using clang::MemberExpr;
using clang::ParmVarDecl;
using clang::RecursiveASTVisitor;
using clang::SourceLocation;
using clang::SourceManager;
using clang::Stmt;
using clang::StringLiteral;
using clang::UnaryOperator;
using clang::VarDecl;
using clang::ast_matchers::cxxConstructorDecl;
using clang::ast_matchers::isDefinition;
using clang::ast_matchers::isExpansionInMainFile;
using clang::ast_matchers::MatchFinder;
using clang::ast_matchers::unless;

llvm::cl::OptionCategory RewriterCategory("skippy-stage-rewriter options");

llvm::cl::opt<std::string>
    SourceRoot("source-root",
               llvm::cl::desc("Root of the prepared llama.cpp source tree"),
               llvm::cl::value_desc("path"), llvm::cl::Required,
               llvm::cl::cat(RewriterCategory));

llvm::cl::opt<std::string> ReportPath(
    "report",
    llvm::cl::desc("Write the deterministic JSON report to this path"),
    llvm::cl::value_desc("path"), llvm::cl::Required,
    llvm::cl::cat(RewriterCategory));

llvm::cl::opt<std::string> LlamaCommit(
    "llama-commit",
    llvm::cl::desc("Exact llama.cpp commit represented by the source tree"),
    llvm::cl::value_desc("sha"), llvm::cl::Required,
    llvm::cl::cat(RewriterCategory));

llvm::cl::opt<bool>
    Apply("apply", llvm::cl::desc("Apply proven edits to the source tree"),
          llvm::cl::init(false), llvm::cl::cat(RewriterCategory));

struct Edit {
  std::string kind;
  std::string file;
  uint64_t offset = 0;
  uint64_t length = 0;
  std::string text;
};

struct Proof {
  std::string loop_var;
  std::string loop_start;
  std::string loop_end;
  std::string activation_in;
  std::string activation_out;
  bool embedding_owner = false;
  bool output_owner = false;
  std::vector<std::string> nonlocal_exits;
  std::string execution_scope = "partitioned_decoder";
  std::vector<std::string> scope_evidence;
};

struct BuilderReport {
  std::string file;
  std::string constructor;
  unsigned line = 0;
  std::string verdict;
  std::string unsupported_reason;
  Proof proof;
  std::vector<Edit> edits;
};

std::string sourceText(clang::SourceRange range, const SourceManager &sm,
                       const clang::LangOptions &lang) {
  if (range.isInvalid() || range.getBegin().isMacroID() ||
      range.getEnd().isMacroID()) {
    return {};
  }
  return clang::Lexer::getSourceText(
             clang::CharSourceRange::getTokenRange(range), sm, lang)
      .str();
}

std::optional<std::string> referencedName(const Expr *expr) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  expr = expr->IgnoreParenImpCasts();
  if (const auto *ref = llvm::dyn_cast<DeclRefExpr>(expr)) {
    return ref->getDecl()->getNameAsString();
  }
  if (const auto *member = llvm::dyn_cast<clang::MemberExpr>(expr)) {
    return member->getMemberDecl()->getNameAsString();
  }
  return std::nullopt;
}

const FunctionDecl *directCallee(const CallExpr *call) {
  return call == nullptr ? nullptr : call->getDirectCallee();
}

std::optional<std::pair<uint64_t, uint64_t>>
tokenRange(clang::SourceRange range, const SourceManager &sm,
           const clang::LangOptions &lang);

std::vector<const BinaryOperator *> assignmentsTo(const Stmt *root,
                                                  llvm::StringRef variable);

struct HyperconnectionPrelude {
  const VarDecl *carried_decl = nullptr;
  const BinaryOperator *repeat_assignment = nullptr;
  const Stmt *repeat_statement = nullptr;
  const CallExpr *repeat_call = nullptr;
  bool repeat_is_initializer = false;
  std::vector<const Stmt *> embedding_prelude_statements;
  std::string width;
  std::string multiplicity;
  std::string tokens;
};

struct AltupPrelude {
  const CompoundStmt *statement = nullptr;
  const CallExpr *repeat_call = nullptr;
  std::string width;
  std::string tokens;
  std::string count;
  // Name of the file-local static view-slice helper the builder uses for its
  // altup slices. Discovered from the AST by shape, never by upstream naming.
  std::string slice_helper;
};

struct PerLayerTokenProjection {
  const CallExpr *build_call = nullptr;
  const CallExpr *project_call = nullptr;
  const Stmt *build_statement = nullptr;
  const IfStmt *owner = nullptr;
  std::string variable;
};

struct RangeAwareInput {
  const CallExpr *build_call = nullptr;
  const Stmt *build_statement = nullptr;
  std::string variable;
};

struct RwkvFirstValue {
  const CallExpr *time_mix_call = nullptr;
  const Stmt *time_mix_statement = nullptr;
  const Stmt *next_statement = nullptr;
  std::string variable;
};

bool containsName(const Stmt *statement, llvm::StringRef target) {
  class Visitor final : public RecursiveASTVisitor<Visitor> {
  public:
    explicit Visitor(llvm::StringRef target) : target_(target) {}

    bool VisitDeclRefExpr(DeclRefExpr *ref) {
      found_ |= ref->getDecl()->getNameAsString() == target_;
      return !found_;
    }

    bool VisitMemberExpr(clang::MemberExpr *member) {
      found_ |= member->getMemberDecl()->getNameAsString() == target_;
      return !found_;
    }

    bool found() const { return found_; }

  private:
    llvm::StringRef target_;
    bool found_ = false;
  } visitor(target);
  visitor.TraverseStmt(const_cast<Stmt *>(statement));
  return visitor.found();
}

bool containsLayerBound(const Expr *expression) {
  class Visitor final : public RecursiveASTVisitor<Visitor> {
  public:
    bool VisitDeclRefExpr(DeclRefExpr *ref) {
      found_ |= llvm::StringRef(ref->getDecl()->getNameAsString())
                    .contains("n_layer");
      return !found_;
    }

    bool VisitMemberExpr(clang::MemberExpr *member) {
      found_ |= llvm::StringRef(member->getMemberDecl()->getNameAsString())
                    .contains("n_layer");
      return !found_;
    }

    bool found() const { return found_; }

  private:
    bool found_ = false;
  } visitor;
  visitor.TraverseStmt(const_cast<Expr *>(expression));
  return visitor.found();
}

// A loop that walks a layer-count bound or indexes the model's per-layer
// tensor array: the recognition shared by every delegated-domain proof.
bool isLayerDomainLoop(const ForStmt *loop) {
  const auto *condition =
      llvm::dyn_cast_or_null<BinaryOperator>(loop->getCond());
  if (condition == nullptr || condition->getOpcode() != clang::BO_LT) {
    return false;
  }
  if (containsLayerBound(condition->getRHS())) {
    return true;
  }
  // The body is checked directly: an unbraced loop body is still a domain
  // the visit plan must recognize, so it refuses rather than skips it.
  const Stmt *body = loop->getBody();
  return body != nullptr && containsName(body, "layers");
}

// Layer-loop bounds of helper bodies that constructor loops delegate their
// repeating-layer work to. Only callees reached from statements inside the
// constructor are inspected, so the evidence stays local to the translation
// unit and cannot come from unrelated code.
std::vector<std::string>
delegatedLayerLoopBounds(const CompoundStmt *constructor_body,
                         const SourceManager &sm,
                         const clang::LangOptions &lang) {
  if (constructor_body == nullptr) {
    return {};
  }
  std::vector<const CallExpr *> delegating_calls;
  class LoopVisitor final : public RecursiveASTVisitor<LoopVisitor> {
  public:
    bool VisitForStmt(ForStmt *loop) {
      if (const auto *body = llvm::dyn_cast_or_null<CompoundStmt>(loop->getBody())) {
        bodies_.push_back(body);
      }
      return true;
    }
    const std::vector<const CompoundStmt *> &bodies() const { return bodies_; }

  private:
    std::vector<const CompoundStmt *> bodies_;
  } loop_visitor;
  loop_visitor.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));

  class CallVisitor final : public RecursiveASTVisitor<CallVisitor> {
  public:
    bool VisitCallExpr(CallExpr *call) {
      calls_.push_back(call);
      return true;
    }
    const std::vector<const CallExpr *> &calls() const { return calls_; }

  private:
    std::vector<const CallExpr *> calls_;
  };

  class BoundVisitor final : public RecursiveASTVisitor<BoundVisitor> {
  public:
    BoundVisitor(const SourceManager &sm, const clang::LangOptions &lang,
                 std::vector<std::string> &bounds)
        : sm_(sm), lang_(lang), bounds_(bounds) {}

    bool VisitForStmt(ForStmt *loop) {
      const auto *condition =
          llvm::dyn_cast_or_null<BinaryOperator>(loop->getCond());
      if (condition == nullptr || condition->getOpcode() != clang::BO_LT) {
        return true;
      }
      // Conventional helper layer loops either use a layer-count bound or
      // index the model's per-layer tensor array inside the loop body.
      if (!isLayerDomainLoop(loop)) {
        return true;
      }
      std::string bound =
          sourceText(condition->getRHS()->getSourceRange(), sm_, lang_);
      if (!bound.empty()) {
        bounds_.push_back(std::move(bound));
      }
      return true;
    }

  private:
    const SourceManager &sm_;
    const clang::LangOptions &lang_;
    std::vector<std::string> &bounds_;
  };

  std::vector<std::string> bounds;
  CallVisitor call_visitor;
  for (const CompoundStmt *body : loop_visitor.bodies()) {
    call_visitor.TraverseStmt(const_cast<CompoundStmt *>(body));
  }
  for (const CallExpr *call : call_visitor.calls()) {
    const FunctionDecl *callee = directCallee(call);
    if (callee == nullptr || !callee->hasBody()) {
      continue;
    }
    BoundVisitor bound_visitor(sm, lang, bounds);
    bound_visitor.TraverseStmt(const_cast<Stmt *>(callee->getBody()));
  }
  std::sort(bounds.begin(), bounds.end());
  bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
  return bounds;
}

std::string stableLoopEnd(const Expr *expression, const SourceManager &sm,
                          const clang::LangOptions &lang) {
  const Expr *normalized = expression->IgnoreParenImpCasts();
  if (const auto *reference = llvm::dyn_cast<DeclRefExpr>(normalized)) {
    if (const auto *variable = llvm::dyn_cast<VarDecl>(reference->getDecl())) {
      if (variable->getType().isConstQualified() && variable->hasInit()) {
        const std::string initializer =
            sourceText(variable->getInit()->getSourceRange(), sm, lang);
        if (!initializer.empty()) {
          return initializer;
        }
      }
    }
  }
  return sourceText(expression->getSourceRange(), sm, lang);
}

const Stmt *directChildContaining(const CompoundStmt *body, const Stmt *needle,
                                  const SourceManager &sm,
                                  const clang::LangOptions &lang) {
  const auto needle_range = tokenRange(needle->getSourceRange(), sm, lang);
  if (!needle_range) {
    return nullptr;
  }
  for (const Stmt *statement : body->body()) {
    const auto statement_range =
        tokenRange(statement->getSourceRange(), sm, lang);
    if (!statement_range) {
      continue;
    }
    if (statement_range->first <= needle_range->first &&
        statement_range->first + statement_range->second >=
            needle_range->first + needle_range->second) {
      return statement;
    }
  }
  return nullptr;
}

std::optional<std::string> assignedName(const CallExpr *call,
                                        ASTContext &context) {
  clang::DynTypedNode current = clang::DynTypedNode::create(*call);
  for (unsigned depth = 0; depth < 24; ++depth) {
    const auto parents = context.getParents(current);
    if (parents.size() != 1) {
      return std::nullopt;
    }
    const auto &parent = parents[0];
    if (const auto *binary = parent.get<BinaryOperator>()) {
      if (binary->isAssignmentOp()) {
        return referencedName(binary->getLHS());
      }
    }
    if (const auto *variable = parent.get<VarDecl>()) {
      return variable->getNameAsString();
    }
    if (parent.get<CompoundStmt>() != nullptr) {
      return std::nullopt;
    }
    current = parent;
  }
  return std::nullopt;
}

std::optional<uint64_t> fileOffset(SourceLocation location,
                                   const SourceManager &sm) {
  if (location.isInvalid() || location.isMacroID()) {
    return std::nullopt;
  }
  location = sm.getSpellingLoc(location);
  if (!location.isValid() || !sm.isWrittenInMainFile(location)) {
    return std::nullopt;
  }
  return sm.getFileOffset(location);
}

// Ordering by source offset only needs to know where the construct sits in the
// main file. A statement that expands from a macro - GGML_ASSERT wraps its
// comparison in a do/while - has only a macro location, so use the expansion
// site where fileOffset deliberately gives up on the spelling.
std::optional<uint64_t> expansionOffset(SourceLocation location,
                                        const SourceManager &sm) {
  if (location.isInvalid()) {
    return std::nullopt;
  }
  location = sm.getExpansionLoc(location);
  if (!location.isValid() || !sm.isWrittenInMainFile(location)) {
    return std::nullopt;
  }
  return sm.getFileOffset(location);
}

std::optional<std::pair<uint64_t, uint64_t>>
tokenRange(clang::SourceRange range, const SourceManager &sm,
           const clang::LangOptions &lang) {
  const auto begin = fileOffset(range.getBegin(), sm);
  const SourceLocation end_location = clang::Lexer::getLocForEndOfToken(
      sm.getSpellingLoc(range.getEnd()), 0, sm, lang);
  const auto end = fileOffset(end_location, sm);
  if (!begin || !end || *end < *begin) {
    return std::nullopt;
  }
  return std::pair<uint64_t, uint64_t>{*begin, *end - *begin};
}

std::string indentationAt(SourceLocation location, const SourceManager &sm) {
  location = sm.getSpellingLoc(location);
  if (!location.isValid() || !sm.isWrittenInMainFile(location)) {
    return {};
  }
  const char *data = sm.getCharacterData(location);
  const unsigned column = sm.getSpellingColumnNumber(location);
  std::string indent;
  for (unsigned i = 1; i < column; ++i) {
    const char ch = data[-static_cast<ptrdiff_t>(column - i)];
    if (ch != ' ' && ch != '\t') {
      return {};
    }
    indent.push_back(ch);
  }
  return indent;
}

class ExitVisitor final : public RecursiveASTVisitor<ExitVisitor> {
public:
  ExitVisitor(ASTContext &context, const ForStmt *target)
      : context_(context), target_(target) {}

  bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

  bool VisitReturnStmt(clang::ReturnStmt *) {
    exits.emplace_back("return");
    return true;
  }

  bool VisitGotoStmt(clang::GotoStmt *) {
    exits.emplace_back("goto");
    return true;
  }

  bool VisitCXXThrowExpr(clang::CXXThrowExpr *) {
    exits.emplace_back("throw");
    return true;
  }

  bool VisitBreakStmt(clang::BreakStmt *statement) {
    if (targetsLayerLoop(statement, true)) {
      exits.emplace_back("break");
    }
    return true;
  }

  bool VisitContinueStmt(clang::ContinueStmt *statement) {
    if (targetsLayerLoop(statement, false)) {
      continues.push_back(statement);
    }
    return true;
  }

  std::vector<std::string> exits;
  std::vector<const clang::ContinueStmt *> continues;

private:
  bool targetsLayerLoop(const Stmt *statement, bool breakable) const {
    clang::DynTypedNode current = clang::DynTypedNode::create(*statement);
    for (unsigned depth = 0; depth < 48; ++depth) {
      const auto parents = context_.getParents(current);
      if (parents.size() != 1) {
        return false;
      }
      const auto &parent = parents[0];
      if (const auto *loop = parent.get<ForStmt>()) {
        return loop == target_;
      }
      if (parent.get<clang::WhileStmt>() != nullptr ||
          parent.get<clang::DoStmt>() != nullptr ||
          (breakable && parent.get<clang::SwitchStmt>() != nullptr)) {
        return false;
      }
      current = parent;
    }
    return false;
  }

  ASTContext &context_;
  const ForStmt *target_;
};

int layerLoopScore(const ForStmt *loop, llvm::StringRef activation,
                   const SourceManager &sm, const clang::LangOptions &lang) {
  const auto *body = llvm::dyn_cast<CompoundStmt>(loop->getBody());
  const auto *condition =
      llvm::dyn_cast_or_null<BinaryOperator>(loop->getCond());
  if (body == nullptr || condition == nullptr) {
    return -1;
  }

  class Visitor final : public RecursiveASTVisitor<Visitor> {
  public:
    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitCallExpr(CallExpr *call) {
      const auto *callee = directCallee(call);
      if (callee == nullptr) {
        return true;
      }
      const std::string name = callee->getNameAsString();
      has_cvec |= name == "build_cvec";
      if (name == "cb" && call->getNumArgs() >= 2) {
        const auto *label = llvm::dyn_cast<StringLiteral>(
            call->getArg(1)->IgnoreParenImpCasts());
        if (label != nullptr) {
          const llvm::StringRef value = label->getString();
          has_layer_output |= value == "l_out" || value == "l_last";
        }
      }
      return true;
    }

    bool has_cvec = false;
    bool has_layer_output = false;
  } visitor;
  visitor.TraverseStmt(const_cast<CompoundStmt *>(body));

  int score = 0;
  score += visitor.has_cvec ? 16 : 0;
  score += visitor.has_layer_output ? 16 : 0;
  score += containsName(body, "layers") ? 4 : 0;
  score += assignmentsTo(body, activation).empty() ? 0 : 8;
  score +=
      sourceText(condition->getRHS()->getSourceRange(), sm, lang) == "il_end"
          ? 2
          : 0;
  return score;
}

std::optional<std::string>
layerCarriedName(const CompoundStmt *body, llvm::StringRef embedding_activation,
                 ASTContext &context, const SourceManager &sm,
                 const clang::LangOptions &lang) {
  if (!assignmentsTo(body, embedding_activation).empty()) {
    return embedding_activation.str();
  }

  struct Candidate {
    uint64_t offset;
    std::string name;
  };
  class Visitor final : public RecursiveASTVisitor<Visitor> {
  public:
    Visitor(ASTContext &context, const SourceManager &sm,
            const clang::LangOptions &lang, std::vector<Candidate> &candidates)
        : context_(context), sm_(sm), lang_(lang), candidates_(candidates) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitCallExpr(CallExpr *call) {
      const auto *callee = directCallee(call);
      if (callee == nullptr) {
        return true;
      }
      const std::string callee_name = callee->getNameAsString();
      std::optional<std::string> name;
      if (callee_name == "build_cvec") {
        name = assignedName(call, context_);
        if (!name && call->getNumArgs() > 0) {
          name = referencedName(call->getArg(0));
        }
      } else if (callee_name == "cb" && call->getNumArgs() >= 2) {
        const auto *label = llvm::dyn_cast<StringLiteral>(
            call->getArg(1)->IgnoreParenImpCasts());
        if (label != nullptr &&
            (label->getString() == "l_out" || label->getString() == "l_last")) {
          name = referencedName(call->getArg(0));
        }
      }
      const auto offset = fileOffset(call->getBeginLoc(), sm_);
      if (name && offset) {
        candidates_.push_back(Candidate{*offset, *name});
      }
      return true;
    }

  private:
    ASTContext &context_;
    const SourceManager &sm_;
    const clang::LangOptions &lang_;
    std::vector<Candidate> &candidates_;
  };

  std::vector<Candidate> candidates;
  Visitor output_visitor(context, sm, lang, candidates);
  output_visitor.TraverseStmt(const_cast<CompoundStmt *>(body));
  if (candidates.empty()) {
    return std::nullopt;
  }
  return std::max_element(candidates.begin(), candidates.end(),
                          [](const Candidate &left, const Candidate &right) {
                            return left.offset < right.offset;
                          })
      ->name;
}

// One cache-slot layer visit in a whole-model builder with multiple
// sequential layer domains: a t_layer_inp element records the layer-carried
// activation while a shared visit counter advances from its pre-increment
// value. The counter ordinal is sequential in program order by construction,
// which is what paired block boundaries require.
struct delegated_visit_domain {
  const ForStmt *loop = nullptr;
  const BinaryOperator *snapshot = nullptr;
  const UnaryOperator *counter_increment = nullptr;
  const VarDecl *counter = nullptr;
};

struct delegated_visit_plan {
  const VarDecl *counter = nullptr;
  std::string carried;
  std::vector<delegated_visit_domain> domains;
};

// Recognize `res->t_layer_inp[counter++] = activation;`.
const BinaryOperator *visitSnapshotAssignment(
    const Stmt *statement, const VarDecl **counter,
    const DeclRefExpr **activation, const UnaryOperator **counter_increment) {
  const auto *assignment = llvm::dyn_cast<BinaryOperator>(statement);
  if (assignment == nullptr || assignment->getOpcode() != clang::BO_Assign) {
    return nullptr;
  }
  // The destination is either a native array subscript or the subscript
  // operator of a member container named t_layer_inp.
  const Expr *index_expression = nullptr;
  const Expr *base_expression = nullptr;
  if (const auto *subscript =
          llvm::dyn_cast<ArraySubscriptExpr>(assignment->getLHS())) {
    index_expression = subscript->getIdx();
    base_expression = subscript->getBase();
  } else if (const auto *subscript = llvm::dyn_cast<clang::CXXOperatorCallExpr>(
                 assignment->getLHS())) {
    if (subscript->getOperator() != clang::OO_Subscript ||
        subscript->getNumArgs() != 2) {
      return nullptr;
    }
    index_expression = subscript->getArg(1);
    base_expression = subscript->getArg(0);
  } else {
    return nullptr;
  }
  const auto *base =
      llvm::dyn_cast<MemberExpr>(base_expression->IgnoreParenImpCasts());
  if (base == nullptr ||
      base->getMemberDecl()->getNameAsString() != "t_layer_inp") {
    return nullptr;
  }
  const auto *increment =
      llvm::dyn_cast<UnaryOperator>(index_expression->IgnoreParenImpCasts());
  if (increment == nullptr || increment->getOpcode() != clang::UO_PostInc) {
    return nullptr;
  }
  const auto *counter_reference = llvm::dyn_cast<DeclRefExpr>(
      increment->getSubExpr()->IgnoreParenImpCasts());
  const auto *counter_decl =
      counter_reference == nullptr
          ? nullptr
          : llvm::dyn_cast<VarDecl>(counter_reference->getDecl());
  if (counter_decl == nullptr) {
    return nullptr;
  }
  const auto *carried =
      llvm::dyn_cast<DeclRefExpr>(assignment->getRHS()->IgnoreParenImpCasts());
  if (carried == nullptr) {
    return nullptr;
  }
  *counter = counter_decl;
  *activation = carried;
  *counter_increment = increment;
  return assignment;
}

std::vector<const ForStmt *> visitCandidateLoops(const Stmt *scope) {
  class Collector final : public RecursiveASTVisitor<Collector> {
  public:
    bool VisitForStmt(ForStmt *loop) { loops.push_back(loop); return true; }
    std::vector<const ForStmt *> loops;
  } collector;
  collector.TraverseStmt(const_cast<Stmt *>(scope));
  return std::move(collector.loops);
}

// Layer-domain helpers that the constructor's own loops delegate their
// repeating-layer work to: callees with a body in this translation unit,
// reached from statements inside those loops. The restriction and intent
// match delegatedLayerLoopBounds. Call sites are kept in source order so a
// helper's snapshot counter can be proven to alias the constructor's
// counter and consecutive invocations of one domain can be compared.
struct delegated_helpers {
  std::map<const CompoundStmt *, const FunctionDecl *> functions;
  std::vector<std::pair<const FunctionDecl *, const CallExpr *>> calls;
};

delegated_helpers
delegatedHelperFunctions(const CompoundStmt *constructor_body,
                         const SourceManager &sm) {
  delegated_helpers helpers;
  if (constructor_body == nullptr) {
    return helpers;
  }
  const auto main_file = sm.getFileID(constructor_body->getBeginLoc());
  std::set<const CallExpr *> seen;
  for (const ForStmt *loop : visitCandidateLoops(constructor_body)) {
    const auto *body = llvm::dyn_cast_or_null<CompoundStmt>(loop->getBody());
    if (body == nullptr) {
      continue;
    }
    class HelperCalls final : public RecursiveASTVisitor<HelperCalls> {
    public:
      bool VisitCallExpr(CallExpr *call) {
        calls.push_back(call);
        return true;
      }
      std::vector<const CallExpr *> calls;
    } call_collector;
    call_collector.TraverseStmt(const_cast<CompoundStmt *>(body));
    for (const CallExpr *call : call_collector.calls) {
      const FunctionDecl *callee = directCallee(call);
      // Parameter identities live on the definition: body references bind to
      // the definition's ParmVarDecls, not to an in-class redeclaration's.
      if (callee != nullptr) {
        callee = callee->getDefinition();
      }
      if (callee == nullptr || !callee->hasBody()) {
        continue;
      }
      const auto *helper_body =
          llvm::dyn_cast_or_null<CompoundStmt>(callee->getBody());
      if (helper_body == nullptr ||
          sm.getFileID(helper_body->getBeginLoc()) != main_file) {
        continue;
      }
      helpers.functions[helper_body] = callee;
      // A call nested in an inner loop is reached once per enclosing loop;
      // it is still one call site.
      if (seen.insert(call).second) {
        helpers.calls.emplace_back(callee, call);
      }
    }
  }
  const auto begin_offset = [&sm](const CallExpr *call) {
    return fileOffset(call->getBeginLoc(), sm);
  };
  std::stable_sort(helpers.calls.begin(), helpers.calls.end(),
                   [&begin_offset](const auto &left, const auto &right) {
                     return begin_offset(left.second) <
                            begin_offset(right.second);
                   });
  return helpers;
}

// Prove the per-visit boundary structure of a whole-model builder whose
// repeating-layer domains are delegated to helper loops: every domain
// iteration must snapshot exactly one t_layer_inp slot from one shared visit
// counter and rebuild the carried activation from a graph-building call
// before any loop exit. Refusal hands the builder to the whole-model
// intervention proof, or to a refusal the report gate turns into a hard stop.
std::optional<delegated_visit_plan>
delegatedVisitPlan(const CompoundStmt *constructor_body,
                   llvm::StringRef activation, ASTContext &context,
                   const SourceManager &sm, const clang::LangOptions &lang) {
  const auto carried_name =
      layerCarriedName(constructor_body, activation, context, sm, lang);
  if (!carried_name) {
    return std::nullopt;
  }
  const std::string carried = *carried_name;
  const delegated_helpers helpers =
      delegatedHelperFunctions(constructor_body, sm);
  const auto &helper_functions = helpers.functions;

  // Every domain is a compound loop body holding exactly one snapshot. The
  // constructor's domains share one counter; a helper's domain may snapshot
  // through a by-reference alias of that counter instead.
  const VarDecl *canonical_counter = nullptr;
  std::vector<delegated_visit_domain> domains;
  std::vector<const UnaryOperator *> snapshot_increments;
  const auto collectDomainLoop = [&](const Stmt *scope) {
    for (const ForStmt *loop : visitCandidateLoops(scope)) {
      const auto *body = llvm::dyn_cast_or_null<CompoundStmt>(loop->getBody());
      if (body == nullptr) {
        // An unbraced layer-domain loop cannot be annotated: its whole body
        // is one statement, so there is no body to hold a begin/end pair.
        // Refusing here keeps the plan from proving a prefix of the
        // builder's domains and leaving the rest without boundaries.
        if (isLayerDomainLoop(loop)) {
          return false;
        }
        continue;
      }
      const BinaryOperator *snapshot = nullptr;
      const VarDecl *counter = nullptr;
      const DeclRefExpr *carried_reference = nullptr;
      const UnaryOperator *increment = nullptr;
      for (const Stmt *statement : body->body()) {
        const VarDecl *statement_counter = nullptr;
        const DeclRefExpr *statement_activation = nullptr;
        const UnaryOperator *statement_increment = nullptr;
        const auto *found = visitSnapshotAssignment(
            statement, &statement_counter, &statement_activation,
            &statement_increment);
        if (found == nullptr) {
          continue;
        }
        if (snapshot != nullptr) {
          return false;
        }
        snapshot = found;
        counter = statement_counter;
        carried_reference = statement_activation;
        increment = statement_increment;
      }
      if (snapshot == nullptr) {
        // A layer domain that never snapshots a visit counter is a domain
        // this plan cannot annotate. Skipping it would prove a prefix of the
        // builder's domains and silently leave the rest without boundaries,
        // so refuse the whole plan: the builder then needs a positive
        // whole-model proof, or the report gate stops the build.
        if (isLayerDomainLoop(loop)) {
          return false;
        }
        continue;
      }
      if (carried_reference->getDecl()->getNameAsString() != carried) {
        return false;
      }
      domains.push_back(
          delegated_visit_domain{loop, snapshot, increment, counter});
      snapshot_increments.push_back(increment);
    }
    return true;
  };
  for (const auto &[helper_body, helper_function] : helper_functions) {
    (void)helper_function;
    if (!collectDomainLoop(helper_body)) {
      return std::nullopt;
    }
  }
  if (!collectDomainLoop(constructor_body)) {
    return std::nullopt;
  }
  // The constructor's domains pin the canonical counter; the first one found
  // in program order carries the zero-initialized ordinal.
  for (const delegated_visit_domain &domain : domains) {
    if (llvm::dyn_cast_or_null<ParmVarDecl>(domain.counter) != nullptr) {
      continue;
    }
    if (canonical_counter == nullptr) {
      canonical_counter = domain.counter;
    }
    if (canonical_counter != domain.counter) {
      return std::nullopt;
    }
  }
  if (domains.empty() || canonical_counter == nullptr) {
    return std::nullopt;
  }

  // A helper domain must snapshot through a by-reference parameter that every
  // call site binds to the constructor's counter, or through the counter
  // itself. Anything else breaks the shared ordinal space.
  std::set<const ParmVarDecl *> counter_aliases;
  for (const delegated_visit_domain &domain : domains) {
    if (domain.counter == canonical_counter) {
      continue;
    }
    const auto *alias = llvm::dyn_cast_or_null<ParmVarDecl>(domain.counter);
    if (alias == nullptr || !alias->getType()->isReferenceType()) {
      return std::nullopt;
    }
    const FunctionDecl *owner = nullptr;
    for (const auto &[helper_body, helper_function] : helper_functions) {
      (void)helper_body;
      for (unsigned index = 0; index < helper_function->getNumParams(); ++index) {
        if (helper_function->getParamDecl(index) == alias) {
          owner = helper_function;
          break;
        }
      }
      if (owner != nullptr) {
        break;
      }
    }
    if (owner == nullptr) {
      return std::nullopt;
    }
    const unsigned position = alias->getFunctionScopeIndex();
    // The edit instruments the shared helper body, so every call to it
    // emits boundaries, not only the calls the constructor's layer loops
    // reach. A call bound to another counter would emit duplicate or
    // shifted ordinals the stage validator rejects, so validate the alias
    // binding at every call site before emitting the helper's edits.
    class HelperCallSites final : public RecursiveASTVisitor<HelperCallSites> {
    public:
      bool VisitCallExpr(CallExpr *call) {
        const auto *callee = call->getDirectCallee();
        if (callee != nullptr) {
          calls.emplace_back(callee->getDefinition(), call);
        }
        return true;
      }
      std::vector<std::pair<const FunctionDecl *, const CallExpr *>> calls;
    } constructor_calls;
    constructor_calls.TraverseStmt(
        const_cast<CompoundStmt *>(constructor_body));
    bool bound_at_every_call = false;
    for (const auto &[callee, call] : constructor_calls.calls) {
      if (callee != owner || position >= call->getNumArgs()) {
        continue;
      }
      const auto *argument = llvm::dyn_cast<DeclRefExpr>(
          call->getArg(position)->IgnoreParenImpCasts());
      if (argument == nullptr || argument->getDecl() != canonical_counter) {
        return std::nullopt;
      }
      bound_at_every_call = true;
    }
    if (!bound_at_every_call) {
      return std::nullopt;
    }
    counter_aliases.insert(alias);
  }
  // A local reference alias (`int &slot = visit;`) redirects counter writes
  // to the counter itself, so a write through an alias is judged like a
  // write through the counter: only the snapshot increment may write, and
  // an alias-based shift around the snapshot is refused by the same rule
  // that would catch a direct write. A reference chain reaches the counter
  // when every hop binds a reference to a known counter declaration; a
  // value copy (`int local = visit;`) does not redirect anything.
  const auto counter_decls = [&canonical_counter,
                              &counter_aliases](const VarDecl *counter) {
    if (counter == nullptr) {
      return false;
    }
    if (counter == canonical_counter) {
      return true;
    }
    const auto *alias = llvm::dyn_cast<ParmVarDecl>(counter);
    if (alias != nullptr && counter_aliases.count(alias) != 0) {
      return true;
    }
    if (!counter->getType()->isReferenceType()) {
      return false;
    }
    const VarDecl *current = counter;
    for (unsigned depth = 0; current != nullptr && depth < 16; ++depth) {
      if (current == canonical_counter) {
        return true;
      }
      const auto *hop = llvm::dyn_cast<ParmVarDecl>(current);
      if (hop != nullptr && counter_aliases.count(hop) != 0) {
        return true;
      }
      if (!current->getType()->isReferenceType()) {
        return false;
      }
      const Expr *init = current->getInit();
      if (init == nullptr) {
        return false;
      }
      const auto *source =
          llvm::dyn_cast<DeclRefExpr>(init->IgnoreParenImpCasts());
      if (source == nullptr) {
        return false;
      }
      current = llvm::dyn_cast_or_null<VarDecl>(source->getDecl());
    }
    return false;
  };

  for (size_t outer_index = 0; outer_index < domains.size(); ++outer_index) {
    const auto outer_begin =
        fileOffset(domains[outer_index].loop->getBeginLoc(), sm);
    const auto outer_end = fileOffset(domains[outer_index].loop->getEndLoc(), sm);
    if (!outer_begin || !outer_end) {
      return std::nullopt;
    }
    for (size_t inner_index = 0; inner_index < domains.size(); ++inner_index) {
      if (inner_index == outer_index) {
        continue;
      }
      const auto inner_begin =
          fileOffset(domains[inner_index].loop->getBeginLoc(), sm);
      if (inner_begin && *outer_begin < *inner_begin && *inner_begin < *outer_end) {
        return std::nullopt;
      }
    }
  }

  // The counter is a constructor-local zero-initialized slot ordinal and the
  // snapshots are its only writers, so visit order is program order.
  class CounterDecl final : public RecursiveASTVisitor<CounterDecl> {
  public:
    CounterDecl(const VarDecl *counter, const SourceManager &sm,
                const clang::LangOptions &lang)
        : counter_(counter), sm_(sm), lang_(lang) {}
    bool VisitVarDecl(VarDecl *decl) {
      if (decl == counter_ && decl->hasInit()) {
        // Automatic local only: a function-local static survives the first
        // construction, so the next graph's ordinals would start past zero.
        // The initializer must therefore run once per graph construction.
        const bool per_construction =
            decl->isLocalVarDecl() && decl->hasLocalStorage() &&
            decl->getStorageClass() != clang::SC_Static;
        zero_local_ = per_construction &&
            sourceText(decl->getInit()->getSourceRange(), sm_, lang_) == "0";
      }
      return true;
    }
    bool found() const { return zero_local_; }

  private:
    const VarDecl *counter_;
    const SourceManager &sm_;
    const clang::LangOptions &lang_;
    bool zero_local_ = false;
  } counter_decl(canonical_counter, sm, lang);
  counter_decl.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  if (!counter_decl.found()) {
    return std::nullopt;
  }

  class CounterWrites final : public RecursiveASTVisitor<CounterWrites> {
  public:
    CounterWrites(std::function<bool(const VarDecl *)> is_counter)
        : is_counter_(std::move(is_counter)) {}
    bool VisitUnaryOperator(UnaryOperator *operation) {
      if (operation->isIncrementDecrementOp()) {
        const auto *reference = llvm::dyn_cast<DeclRefExpr>(
            operation->getSubExpr()->IgnoreParenImpCasts());
        if (reference != nullptr && is_counter_(llvm::dyn_cast<VarDecl>(reference->getDecl()))) {
          record(operation);
        }
      }
      return true;
    }
    bool VisitBinaryOperator(BinaryOperator *operation) {
      if (operation->getOpcode() == clang::BO_Assign ||
          operation->isCompoundAssignmentOp()) {
        const auto *reference = llvm::dyn_cast<DeclRefExpr>(
            operation->getLHS()->IgnoreParenImpCasts());
        if (reference != nullptr && is_counter_(llvm::dyn_cast<VarDecl>(reference->getDecl()))) {
          record(operation);
        }
      }
      return true;
    }
    std::vector<const Stmt *> writes;
    // Writes the constructor's own body performs. A delegated helper is
    // defined elsewhere in the file, so its offset says nothing about when the
    // constructor's count is complete: it runs inside the domain loop that the
    // closing comparison follows.
    std::vector<const Stmt *> constructor_writes;
    bool in_constructor = true;

  private:
    void record(const Stmt *write) {
      writes.push_back(write);
      if (in_constructor) {
        constructor_writes.push_back(write);
      }
    }

    // Stored by value: binding the lambda's implicit conversion by
    // reference dangles the temporary before the second traversal.
    const std::function<bool(const VarDecl *)> is_counter_;
  } counter_writes(counter_decls);
  counter_writes.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  counter_writes.in_constructor = false;
  for (const auto &[helper_body, helper_function] : helper_functions) {
    (void)helper_function;
    counter_writes.TraverseStmt(const_cast<CompoundStmt *>(helper_body));
  }
  for (const Stmt *write : counter_writes.writes) {
    if (std::find(snapshot_increments.begin(), snapshot_increments.end(),
                  write) == snapshot_increments.end()) {
      return std::nullopt;
    }
  }

  // The last counter write bounds which comparisons can decide the completed
  // visit count: a check placed before a later visit orders only a prefix.
  // A delegated helper writes at its call site, so that call site bounds the
  // comparison too; the helper's own definition may sit anywhere in the file.
  std::optional<uint64_t> last_write_offset;
  const auto include_write = [&last_write_offset, &sm](const SourceLocation location) {
    const auto offset = expansionOffset(location, sm);
    if (offset && (!last_write_offset || *last_write_offset < *offset)) {
      last_write_offset = offset;
    }
  };
  for (const Stmt *write : counter_writes.constructor_writes) {
    include_write(write->getBeginLoc());
  }
  for (const auto &[helper_function, call] : helpers.calls) {
    (void)helper_function;
    include_write(call->getBeginLoc());
  }
  if (!last_write_offset) {
    return std::nullopt;
  }

  // The closing assertion ties the visit space to the model's cache-slot
  // space, so emitted boundary pairs cover exactly one slot per visit.
  class CounterEquality final : public RecursiveASTVisitor<CounterEquality> {
  public:
    CounterEquality(const VarDecl *counter, ASTContext &context,
                    const SourceManager &sm, uint64_t last_write_offset)
        : counter_(counter), context_(context), sm_(sm),
          last_write_offset_(last_write_offset) {}
    bool VisitBinaryOperator(BinaryOperator *operation) {
      if (operation->getOpcode() != clang::BO_EQ &&
          operation->getOpcode() != clang::BO_NE) {
        return true;
      }
      // A member operand arrives as an implicit `this->` member access, and
      // the counter operand must be the exact visit variable.
      const auto names_layers = [](const Expr *expression) {
        const Expr *normalized = expression->IgnoreParenImpCasts();
        const clang::ValueDecl *declaration = nullptr;
        if (const auto *reference = llvm::dyn_cast<DeclRefExpr>(normalized)) {
          declaration = reference->getDecl();
        } else if (const auto *member = llvm::dyn_cast<MemberExpr>(normalized)) {
          declaration = member->getMemberDecl();
        }
        return declaration != nullptr &&
               llvm::StringRef(declaration->getNameAsString())
                   .contains("n_layer");
      };
      const auto is_counter = [this](const Expr *expression) {
        const auto *reference =
            llvm::dyn_cast<DeclRefExpr>(expression->IgnoreParenImpCasts());
        return reference != nullptr && reference->getDecl() == counter_;
      };
      if ((is_counter(operation->getLHS()) && names_layers(operation->getRHS())) ||
          (is_counter(operation->getRHS()) && names_layers(operation->getLHS()))) {
        // A comparison proves the visit space only when a mismatch cannot
        // proceed: it must either return the verdict (assertion style) or
        // govern an `if` whose mismatch branch does not fall through. A
        // comparison that merely reports a mismatch, or that is discarded,
        // proves nothing about the visit count. It must also decide the
        // completed count rather than a prefix, so it has to follow the last
        // counter write and sit outside every loop: a check inside a domain
        // loop judges the count of an iteration that has not finished.
        const auto offset = expansionOffset(operation->getBeginLoc(), sm_);
        if (offset && last_write_offset_ < *offset && !inside_loop(operation)) {
          reaches_ = reaches_ || enforced(operation);
        }
      }
      return true;
    }
    bool found() const { return reaches_; }

  private:
    bool inside_loop(const Stmt *statement) const {
      const Stmt *current = statement;
      for (unsigned depth = 0; depth < 32; ++depth) {
        const auto parents = context_.getParents(*current);
        if (parents.empty()) {
          return false;
        }
        const Stmt *parent = parents[0].get<Stmt>();
        if (parent == nullptr) {
          return false;
        }
        // GGML_ASSERT expands to `do { ... } while (0)`: its body runs once,
        // so a comparison inside it still decides the completed count.
        if (const auto *do_statement = llvm::dyn_cast<clang::DoStmt>(parent)) {
          Expr::EvalResult condition;
          const bool runs_once =
              do_statement->getCond()->EvaluateAsInt(condition, context_) &&
              condition.Val.isInt() && condition.Val.getInt().isZero();
          if (!runs_once) {
            return true;
          }
        } else if (llvm::isa<ForStmt, clang::WhileStmt,
                            clang::CXXForRangeStmt>(parent)) {
          return true;
        }
        current = parent;
      }
      return false;
    }
    // A statement sequence that cannot fall through normally: a return, a
    // throw, or an abort/trap call, possibly behind a block whose last
    // statement has that effect. A `continue` or `break` only leaves the
    // enclosing loop, so the construction would still finish with the
    // mismatch unproven and neither counts.
    static bool terminates(const Stmt *statement) {
      if (statement == nullptr) {
        return false;
      }
      if (const auto *body = llvm::dyn_cast<CompoundStmt>(statement)) {
        const Stmt *last = nullptr;
        for (const Stmt *child : body->body()) {
          last = child;
        }
        return last != nullptr && terminates(last);
      }
      if (llvm::isa<clang::ReturnStmt, clang::CXXThrowExpr>(statement)) {
        return true;
      }
      const auto *expression = llvm::dyn_cast<clang::Expr>(statement);
      if (expression == nullptr) {
        return false;
      }
      const auto *call = llvm::dyn_cast<CallExpr>(
          expression->IgnoreParenImpCasts());
      if (call == nullptr) {
        return false;
      }
      const FunctionDecl *callee = call->getDirectCallee();
      return callee != nullptr &&
             llvm::StringRef(callee->getNameAsString()).ends_with("abort");
    }

    // Whether a mismatch of this comparison provably stops the construction.
    // The comparison must govern an `if` and the branch reached on mismatch
    // must not fall through, or the comparison must be returned so a false
    // verdict rejects the count. `!` flips which branch is the failure path;
    // `&&`/`||` leave the polarity unknowable and are refused.
    bool enforced(const BinaryOperator *operation) const {
      bool negated = false;
      const Stmt *current = operation;
      for (unsigned depth = 0; depth < 32; ++depth) {
        const auto parents = context_.getParents(*current);
        if (parents.empty()) {
          return false;
        }
        const clang::DynTypedNode parent = parents[0];
        if (parent.get<clang::ReturnStmt>() != nullptr) {
          return true;
        }
        if (const auto *statement = parent.get<IfStmt>()) {
          if (statement->getCond() != current) {
            return false;
          }
          const bool mismatch_is_then =
              operation->getOpcode() == clang::BO_NE ? !negated : negated;
          const Stmt *failure =
              mismatch_is_then ? statement->getThen() : statement->getElse();
          return terminates(failure);
        }
        const Expr *expression = parent.get<Expr>();
        if (expression == nullptr) {
          return false;
        }
        if (const auto *unary = llvm::dyn_cast<UnaryOperator>(expression)) {
          if (unary->getOpcode() != clang::UO_LNot) {
            return false;
          }
          negated = !negated;
        } else if (!llvm::isa<clang::ImplicitCastExpr, clang::ParenExpr,
                              clang::FullExpr>(expression)) {
          return false;
        }
        current = expression;
      }
      return false;
    }

    const VarDecl *counter_;
    ASTContext &context_;
    const SourceManager &sm_;
    uint64_t last_write_offset_;
    bool reaches_ = false;
  } counter_equality(canonical_counter, context, sm, *last_write_offset);
  counter_equality.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  if (!counter_equality.found()) {
    return std::nullopt;
  }

  // Each domain iteration rebuilds the carried activation with a graph call
  // after the snapshot and before every continue, so the exit boundary is
  // always that slot's output. Rebuilds may sit inside conditionals but never
  // inside another loop, which would repeat one slot's work per iteration.
  //
  // Every path to a `continue` must have executed the domain's snapshot and,
  // after it, a rebuild of the carried activation, and a path that falls out
  // of the body must have done the same so the next domain entry starts from
  // this slot's output. Source offsets cannot prove that: a rebuild placed
  // inside a conditional can carry a lower offset than a `continue` that
  // skips the very branch holding it. Walk the body branch by branch instead,
  // tracking what each path has executed, and intersect the branches of a
  // conditional so only facts that hold on every path satisfy a `continue`.
  class ContinuePaths final {
  public:
    struct path_state {
      bool snapshot_seen = false;
      bool rebuilt = false;
    };

    ContinuePaths(const CompoundStmt *body, const VarDecl *carried,
                  const BinaryOperator *snapshot, ASTContext &context)
        : carried_(carried), snapshot_(snapshot), context_(context) {
      // Walk once, after every flag is initialized: the walk records the
      // exit state and may set `refused_`.
      exit_ = walk(body, {});
    }

    bool refused() const { return refused_; }
    const std::vector<const ContinueStmt *> &observed() const {
      return observed_;
    }
    // State of the path that falls out of the body; nullopt when every path
    // jumps (a `continue` or a proven nonlocal exit).
    const std::optional<path_state> &exit_state() const { return exit_; }

  private:
    static void merge(path_state &into, const path_state &branch) {
      into.snapshot_seen = into.snapshot_seen && branch.snapshot_seen;
      into.rebuilt = into.rebuilt && branch.rebuilt;
    }

    const BinaryOperator *rebuild_assignment(const Stmt *statement) const {
      const auto *operation = llvm::dyn_cast<BinaryOperator>(statement);
      if (operation == nullptr || operation->getOpcode() != clang::BO_Assign) {
        return nullptr;
      }
      // The assignment must target the very declaration the snapshot read,
      // not any local that shares its name: a rebuild of a shadowing local
      // leaves the carried activation untouched, and the exit boundary would
      // then record the slot's input as if it were its output.
      const auto *target = llvm::dyn_cast<DeclRefExpr>(
          operation->getLHS()->IgnoreParenImpCasts());
      if (target == nullptr || target->getDecl() != carried_ ||
          llvm::dyn_cast<CallExpr>(operation->getRHS()->IgnoreParenImpCasts()) ==
              nullptr) {
        return nullptr;
      }
      return operation;
    }

    // The statement's effect from entry to exit; nullopt marks an
    // unreachable exit (continue, break, return). Recursing into the
    // branches of a conditional judges each `continue` by the path that
    // reaches it.
    std::optional<path_state> walk(const Stmt *statement, path_state state) {
      if (const auto *body = llvm::dyn_cast<CompoundStmt>(statement)) {
        for (const Stmt *child : body->body()) {
          const auto next = walk(child, state);
          if (!next) {
            return std::nullopt;
          }
          state = *next;
        }
        return state;
      }
      if (llvm::isa<clang::ContinueStmt>(statement)) {
        if (!state.snapshot_seen || !state.rebuilt) {
          refused_ = true;
        }
        observed_.push_back(llvm::cast<clang::ContinueStmt>(statement));
        return std::nullopt;
      }
      if (llvm::isa<clang::BreakStmt, clang::ReturnStmt>(statement)) {
        return std::nullopt;
      }
      if (const auto *conditional = llvm::dyn_cast<IfStmt>(statement)) {
        const path_state entry = state;
        const auto taken = walk(conditional->getThen(), entry);
        const auto skipped =
            conditional->getElse() == nullptr
                ? std::optional<path_state>(entry)
                : walk(conditional->getElse(), entry);
        if (!taken || !skipped) {
          // A branch that always jumps leaves one surviving exit path.
          if (!taken && !skipped) {
            return std::nullopt;
          }
          return taken ? *taken : *skipped;
        }
        // Join the two arm exits directly: the entry state must not widen
        // the intersection, or an arm-only rebuild would be erased by the
        // pre-snapshot entry and a later `continue` wrongly refused.
        path_state joined = *taken;
        merge(joined, *skipped);
        return joined;
      }
      if (llvm::isa<clang::ForStmt, clang::WhileStmt, clang::DoStmt>(
              statement)) {
        // A nested loop's body may run zero times, so nothing it executes
        // holds on every path past the loop. Its `continue` targets the
        // nested loop, not this domain.
        return state;
      }
      if (llvm::isa<clang::LambdaExpr, clang::SwitchStmt, clang::GotoStmt,
                    clang::CXXThrowExpr>(statement)) {
        // A nested switch's `continue` still targets this domain, so a
        // switch is not modeled: the caller refuses any continue the walk
        // did not observe.
        return state;
      }
      if (statement == snapshot_) {
        // The snapshot starts the slot: a rebuild before it carries the
        // previous iteration's exit, not this one.
        state.snapshot_seen = true;
        state.rebuilt = false;
        return state;
      }
      if (rebuild_assignment(statement) != nullptr) {
        if (state.snapshot_seen) {
          state.rebuilt = true;
        }
        return state;
      }
      return state;
    }

    const VarDecl *carried_ = nullptr;
    const BinaryOperator *snapshot_ = nullptr;
    ASTContext &context_;
    std::vector<const ContinueStmt *> observed_;
    std::optional<path_state> exit_;
    bool refused_ = false;
  };
  for (const delegated_visit_domain &domain : domains) {
    const auto *body = llvm::cast<CompoundStmt>(domain.loop->getBody());
    ExitVisitor exits(context, domain.loop);
    exits.TraverseStmt(const_cast<CompoundStmt *>(body));
    if (!exits.exits.empty()) {
      return std::nullopt;
    }
    // The activation the domain snapshot carries is the declaration every
    // rebuild on this body must assign.
    const auto *snapshot_source = llvm::dyn_cast<DeclRefExpr>(
        domain.snapshot->getRHS()->IgnoreParenImpCasts());
    const auto *carried_decl =
        snapshot_source == nullptr
            ? nullptr
            : llvm::dyn_cast<VarDecl>(snapshot_source->getDecl());
    if (carried_decl == nullptr) {
      return std::nullopt;
    }
    const ContinuePaths paths(body, carried_decl, domain.snapshot, context);
    if (paths.refused() ||
        paths.observed().size() != exits.continues.size()) {
      // A `continue` the walk could not model (for example inside a nested
      // switch) cannot be proven to snapshot and rebuild on its path, and a
      // walk that missed one proves nothing about the ones it did see.
      return std::nullopt;
    }
    if (paths.exit_state() &&
        !(paths.exit_state()->snapshot_seen && paths.exit_state()->rebuilt)) {
      // The path that falls out of the body carries this slot's output into
      // the next domain entry, so it must have snapshotted and rebuilt too.
      return std::nullopt;
    }
    // Every emitted marker names the counter and the carried activation by
    // identifier. A local with either name declared between the domain loop
    // body and a `continue` would capture that call and record the wrong
    // ordinal, so the plan refuses instead of emitting an ambiguous name.
    const auto declares_name = [](const Stmt *statement, llvm::StringRef name) {
      const auto *declaration = llvm::dyn_cast<DeclStmt>(statement);
      if (declaration == nullptr) {
        return false;
      }
      return std::any_of(
          declaration->decls().begin(), declaration->decls().end(),
          [name](const clang::Decl *decl) {
            const auto *variable = llvm::dyn_cast<VarDecl>(decl);
            return variable != nullptr &&
                   variable->getNameAsString() == name;
          });
    };
    const std::string counter_name = domain.counter->getNameAsString();
    const auto shadowed_at = [&](const Stmt *point, llvm::StringRef name) {
      const Stmt *current = point;
      for (unsigned depth = 0; depth < 64; ++depth) {
        const auto parents = context.getParents(*current);
        if (parents.empty()) {
          return false;
        }
        const Stmt *parent = parents[0].get<Stmt>();
        if (parent == nullptr || parent == body) {
          return false;
        }
        if (const auto *compound = llvm::dyn_cast<CompoundStmt>(parent)) {
          for (const Stmt *statement : compound->body()) {
            if (statement == current) {
              break;
            }
            if (declares_name(statement, name)) {
              return true;
            }
          }
        }
        if (const auto *loop = llvm::dyn_cast<ForStmt>(parent)) {
          if (loop->getInit() != nullptr &&
              declares_name(loop->getInit(), name)) {
            return true;
          }
        }
        current = parent;
      }
      return false;
    };
    for (const ContinueStmt *statement : paths.observed()) {
      if (shadowed_at(statement, counter_name) ||
          shadowed_at(statement, carried)) {
        return std::nullopt;
      }
    }
    // The terminal marker is emitted as the body's last statement, so a
    // declaration at any position in the body shadows the names it uses — the
    // walk above only sees declarations that precede a `continue`.
    for (const Stmt *statement : body->body()) {
      if (declares_name(statement, counter_name) ||
          declares_name(statement, carried)) {
        return std::nullopt;
      }
    }
  }

  return delegated_visit_plan{canonical_counter, carried, std::move(domains)};
}

// `ggml_tensor`, or a pointer, reference or array of it.
bool isTensorType(clang::QualType type) {
  for (unsigned depth = 0; depth < 8; ++depth) {
    if (const auto *pointer = type->getAs<clang::PointerType>()) {
      type = pointer->getPointeeType();
    } else if (const auto *reference = type->getAs<clang::ReferenceType>()) {
      type = reference->getPointeeType();
    } else if (type->isArrayType()) {
      type = clang::cast<clang::ArrayType>(type.getTypePtr())->getElementType();
    } else {
      break;
    }
  }
  const auto *record = type->getAs<clang::RecordType>();
  const auto *record_decl = record == nullptr ? nullptr : record->getDecl();
  return record_decl != nullptr &&
         record_decl->getNameAsString() == "ggml_tensor";
}

// Tensor-typed parameters that one of the helper's layer-domain loops
// reassigns while walking the domain: the parameters that hand the layer
// activation on across it. Nested loops are not entered, so a parameter
// counts only when the domain iteration itself carries it.
std::vector<const ParmVarDecl *>
domainCarriedParameters(const FunctionDecl *helper) {
  class Writes final : public RecursiveASTVisitor<Writes> {
  public:
    explicit Writes(const FunctionDecl *helper) {
      for (unsigned index = 0; index < helper->getNumParams(); ++index) {
        const auto *parameter = helper->getParamDecl(index);
        if (isTensorType(parameter->getType())) {
          parameters_.insert(parameter);
        }
      }
    }
    bool TraverseForStmt(ForStmt *) { return true; }
    bool TraverseWhileStmt(clang::WhileStmt *) { return true; }
    bool TraverseDoStmt(clang::DoStmt *) { return true; }
    bool TraverseCXXForRangeStmt(clang::CXXForRangeStmt *) { return true; }
    bool VisitBinaryOperator(BinaryOperator *operation) {
      if (operation->getOpcode() == clang::BO_Assign ||
          operation->isCompoundAssignmentOp()) {
        const auto *reference = llvm::dyn_cast<DeclRefExpr>(
            operation->getLHS()->IgnoreParenImpCasts());
        const auto *parameter =
            reference == nullptr
                ? nullptr
                : llvm::dyn_cast<ParmVarDecl>(reference->getDecl());
        if (parameter != nullptr && parameters_.count(parameter) != 0) {
          written_.push_back(parameter);
        }
      }
      return true;
    }
    std::vector<const ParmVarDecl *> written_;

  private:
    std::set<const ParmVarDecl *> parameters_;
  } writes(helper);
  const auto *body = llvm::dyn_cast_or_null<CompoundStmt>(helper->getBody());
  for (const ForStmt *loop : visitCandidateLoops(body)) {
    if (isLayerDomainLoop(loop)) {
      writes.TraverseStmt(const_cast<Stmt *>(loop->getBody()));
    }
  }
  std::sort(writes.written_.begin(), writes.written_.end());
  writes.written_.erase(std::unique(writes.written_.begin(),
                                    writes.written_.end()),
                        writes.written_.end());
  return std::move(writes.written_);
}

// How a constructor statement intervenes on a carrier variable.
enum class intervention_kind { written, addressed, rebound };

struct carrier_intervention {
  uint64_t offset = 0;
  intervention_kind kind = intervention_kind::written;
  const Stmt *node = nullptr;
  const VarDecl *variable = nullptr;
};

// The statement a block holds directly around a node, so evidence can quote
// what the constructor does rather than a bare operator. Declarations count
// as their statement: `t * v = f(&x);` is the evidence for `&x`.
const Stmt *enclosingBlockStatement(const Stmt *node, ASTContext &context) {
  clang::DynTypedNode current = clang::DynTypedNode::create(*node);
  for (unsigned depth = 0; depth < 64; ++depth) {
    const auto parents = context.getParents(current);
    if (parents.empty()) {
      return nullptr;
    }
    if (parents[0].get<CompoundStmt>() != nullptr) {
      return current.get<Stmt>();
    }
    current = parents[0];
  }
  return nullptr;
}

std::string evidenceText(const Stmt *statement, const SourceManager &sm,
                         const clang::LangOptions &lang) {
  const std::string text =
      statement == nullptr
          ? std::string()
          : sourceText(statement->getSourceRange(), sm, lang);
  std::string line;
  for (const char ch : text) {
    if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
      if (!line.empty() && line.back() != ' ') {
        line.push_back(' ');
      }
      continue;
    }
    line.push_back(ch);
  }
  if (!line.empty() && line.back() == ' ') {
    line.pop_back();
  }
  constexpr size_t limit = 160;
  if (line.size() > limit) {
    line = line.substr(0, limit) + "...";
  }
  return line;
}

// Whether a call can replace the tensor a pointer parameter reaches: the
// callee's body (when this translation unit has it) must assign through the
// parameter a value that is not the pointee itself. `*x = *x` carries the
// tensor through unchanged, so a parameter type alone is not evidence of a
// rebind. A body cannot be shown, so the parameter type decides, as it did
// before the body search existed.
bool writesThroughParameter(const FunctionDecl *callee, unsigned index) {
  if (callee == nullptr || index >= callee->getNumParams()) {
    return true;
  }
  const FunctionDecl *definition = callee->getDefinition();
  const auto *body =
      definition == nullptr
          ? nullptr
          : llvm::dyn_cast_or_null<CompoundStmt>(definition->getBody());
  if (definition == nullptr || body == nullptr ||
      index >= definition->getNumParams()) {
    return true;
  }
  const ParmVarDecl *parameter = definition->getParamDecl(index);
  class PointeeWrites final : public RecursiveASTVisitor<PointeeWrites> {
  public:
    bool VisitBinaryOperator(BinaryOperator *operation) {
      if (operation->getOpcode() != clang::BO_Assign) {
        return true;
      }
      const auto *deref = llvm::dyn_cast<UnaryOperator>(
          operation->getLHS()->IgnoreParenImpCasts());
      if (deref == nullptr || deref->getOpcode() != clang::UO_Deref) {
        return true;
      }
      const auto *target = llvm::dyn_cast<DeclRefExpr>(
          deref->getSubExpr()->IgnoreParenImpCasts());
      if (target == nullptr || target->getDecl() != parameter_) {
        return true;
      }
      // `*x = *x` hands back the same tensor the caller already held.
      const auto *value = llvm::dyn_cast<UnaryOperator>(
          operation->getRHS()->IgnoreParenImpCasts());
      if (value != nullptr && value->getOpcode() == clang::UO_Deref) {
        const auto *source = llvm::dyn_cast<DeclRefExpr>(
            value->getSubExpr()->IgnoreParenImpCasts());
        if (source != nullptr && source->getDecl() == parameter_) {
          return true;
        }
      }
      writes_ = true;
      return true;
    }
    const ParmVarDecl *parameter_ = nullptr;
    bool writes_ = false;
  } writes;
  writes.parameter_ = parameter;
  writes.TraverseStmt(const_cast<CompoundStmt *>(body));
  return writes.writes_;
}

// Prove that a whole-model builder's delegated layer domains cannot carry
// block boundaries. A layer-domain helper hands its activation on through a
// tensor parameter it reassigns while walking the domain, and the domains of
// one builder chain only when every later invocation receives exactly the
// variable the previous one left, untouched in between: block boundaries
// require each entry to be the previous exit. Graph work that replaces,
// writes, or lets a callee rebind that carrier between consecutive
// invocations breaks the chain, so no boundary sequence can partition the
// builder and the graph is whole-model. Consecutive invocations are
// neighbouring call sites, and a site that is the only one of its domain in
// its innermost loop repeats across that loop's back edge. Returns the
// evidence of the first proven intervention in source order; no evidence
// means the builder stays unproven.
std::optional<std::string> delegatedDomainIntervention(
    const CompoundStmt *constructor_body, ASTContext &context,
    const SourceManager &sm, const clang::LangOptions &lang,
    const delegated_helpers &helpers) {
  if (constructor_body == nullptr) {
    return std::nullopt;
  }
  class Interventions final : public RecursiveASTVisitor<Interventions> {
  public:
    Interventions(ASTContext &context, const SourceManager &sm)
        : context_(context), sm_(sm) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitUnaryOperator(UnaryOperator *operation) {
      // `&x` as a call argument is judged by that call's parameter type;
      // anywhere else the address escapes into a pointer.
      if (operation->getOpcode() == clang::UO_AddrOf &&
          !isCallArgument(operation)) {
        record(operation, operation->getSubExpr(),
               intervention_kind::addressed);
      }
      return true;
    }

    bool VisitBinaryOperator(BinaryOperator *operation) {
      if (operation->getOpcode() == clang::BO_Assign ||
          operation->isCompoundAssignmentOp()) {
        record(operation, operation->getLHS(), intervention_kind::written);
      }
      return true;
    }

    bool VisitCallExpr(CallExpr *call) {
      const FunctionDecl *callee = directCallee(call);
      for (unsigned index = 0; index < call->getNumArgs(); ++index) {
        const Expr *argument = call->getArg(index)->IgnoreParenImpCasts();
        const auto *address = llvm::dyn_cast<UnaryOperator>(argument);
        if (address != nullptr && address->getOpcode() != clang::UO_AddrOf) {
          address = nullptr;
        }
        clang::QualType type;
        if (callee == nullptr || index >= callee->getNumParams()) {
          // The variable's value passed to an unknown callee is a read; its
          // address is not.
          if (address == nullptr) {
            continue;
          }
        } else {
          type = callee->getParamDecl(index)->getType();
        }
        // A callee can rebind the caller's variable only through a
        // reference, or through a pointer whose body actually replaces the
        // pointee: a pointer handed to a callee that only reads through it,
        // or that assigns `*x = *x`, leaves the caller's variable alone.
        // Parameter types alone are not evidence of a rebind.
        const bool rebinds =
            type.isNull()
                ? true
                : (type->isReferenceType() ||
                   (type->isPointerType() &&
                    (type->getPointeeType()->isPointerType()
                         ? writesThroughParameter(callee, index)
                         : address != nullptr)));
        if (rebinds) {
          record(call, address != nullptr ? address->getSubExpr() : argument,
                 intervention_kind::rebound);
        }
      }
      return true;
    }

    std::vector<carrier_intervention> found;

  private:
    bool isCallArgument(const Expr *expression) const {
      const Expr *current = expression;
      for (unsigned depth = 0; depth < 16; ++depth) {
        const auto parents = context_.getParents(*current);
        if (parents.empty()) {
          return false;
        }
        if (parents[0].get<CallExpr>() != nullptr) {
          return true;
        }
        const Expr *parent = parents[0].get<Expr>();
        if (parent == nullptr ||
            !llvm::isa<clang::ImplicitCastExpr, clang::ParenExpr,
                       clang::FullExpr>(parent)) {
          return false;
        }
        current = parent;
      }
      return false;
    }

    void record(const Stmt *node, const Expr *operand,
                intervention_kind kind) {
      const auto *reference = llvm::dyn_cast<DeclRefExpr>(
          operand->IgnoreParenImpCasts());
      const auto *variable =
          reference == nullptr
              ? nullptr
              : llvm::dyn_cast<VarDecl>(reference->getDecl());
      const auto offset = fileOffset(node->getBeginLoc(), sm_);
      if (variable == nullptr || !offset) {
        return;
      }
      found.push_back(carrier_intervention{*offset, kind, node, variable});
    }

    ASTContext &context_;
    const SourceManager &sm_;
  } interventions(context, sm);
  interventions.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));

  // [begin, end) source byte range of a node.
  const auto node_range = [&sm, &lang](const Stmt *node)
      -> std::optional<std::pair<uint64_t, uint64_t>> {
    const auto range = tokenRange(node->getSourceRange(), sm, lang);
    if (!range) {
      return std::nullopt;
    }
    return std::pair<uint64_t, uint64_t>{range->first,
                                         range->first + range->second};
  };
  const auto loop_body = [](const Stmt *loop) -> const Stmt * {
    if (const auto *for_loop = llvm::dyn_cast<ForStmt>(loop)) {
      return for_loop->getBody();
    }
    if (const auto *while_loop = llvm::dyn_cast<clang::WhileStmt>(loop)) {
      return while_loop->getBody();
    }
    if (const auto *do_loop = llvm::dyn_cast<clang::DoStmt>(loop)) {
      return do_loop->getBody();
    }
    return llvm::dyn_cast<clang::CXXForRangeStmt>(loop) != nullptr
               ? llvm::cast<clang::CXXForRangeStmt>(loop)->getBody()
               : nullptr;
  };
  const auto innermost_loop = [&context, &loop_body](const Stmt *node)
      -> const Stmt * {
    const Stmt *current = node;
    for (unsigned depth = 0; current != nullptr && depth < 64; ++depth) {
      const auto parents = context.getParents(*current);
      if (parents.empty()) {
        return nullptr;
      }
      const Stmt *parent = parents[0].get<Stmt>();
      if (parent == nullptr) {
        return nullptr;
      }
      if (loop_body(parent) != nullptr) {
        return parent;
      }
      current = parent;
    }
    return nullptr;
  };

  // Source order keeps the evidence of a run reproducible.
  std::vector<std::pair<uint64_t, const FunctionDecl *>> ordered;
  for (const auto &[helper_body, helper] : helpers.functions) {
    (void)helper_body;
    const auto offset = fileOffset(helper->getBeginLoc(), sm);
    if (offset) {
      ordered.emplace_back(*offset, helper);
    }
  }
  std::sort(ordered.begin(), ordered.end(),
            [](const auto &left, const auto &right) {
              return left.first < right.first;
            });

  using region = std::pair<uint64_t, uint64_t>;
  for (const auto &[helper_offset, helper] : ordered) {
    (void)helper_offset;
    const auto parameters = domainCarriedParameters(helper);
    if (parameters.empty()) {
      continue;
    }
    std::vector<const CallExpr *> sites;
    for (const auto &[callee, call] : helpers.calls) {
      if (callee == helper) {
        sites.push_back(call);
      }
    }
    if (sites.empty()) {
      continue;
    }
    // Invocation pairs in execution order, each with the source ranges a
    // statement lies in when it runs between the two invocations.
    //
    // Two sites in different arms of one conditional never run in the same
    // graph: a constructor-invariant flag picks the same branch on every
    // iteration, so the lexical neighbors compare carriers that no
    // execution ever hands to each other. Collect the conditional
    // ancestors of a site with the arm each one entered, and exclude a
    // pair the same conditional holds apart.
    const auto conditional_arms = [&context](const CallExpr *site) {
      std::map<const IfStmt *, bool> arms;
      const Stmt *current = site;
      for (unsigned depth = 0; current != nullptr && depth < 64; ++depth) {
        const auto parents = context.getParents(*current);
        if (parents.empty()) {
          break;
        }
        if (const auto *conditional = parents[0].get<IfStmt>()) {
          if (conditional->getThen() == current) {
            arms[conditional] = true;
          } else if (conditional->getElse() == current) {
            arms[conditional] = false;
          }
        }
        current = parents[0].get<Stmt>();
      }
      return arms;
    };
    std::vector<std::pair<const CallExpr *, const CallExpr *>> pairs;
    std::vector<std::vector<region>> between;
    for (size_t index = 1; index < sites.size(); ++index) {
      const auto previous = node_range(sites[index - 1]);
      const auto next = node_range(sites[index]);
      bool divergent = false;
      if (previous && next) {
        const auto previous_arms = conditional_arms(sites[index - 1]);
        const auto next_arms = conditional_arms(sites[index]);
        for (const auto &[conditional, then_arm] : previous_arms) {
          const auto other = next_arms.find(conditional);
          if (other != next_arms.end() && other->second != then_arm) {
            divergent = true;
            break;
          }
        }
      }
      if (!divergent && previous && next && previous->second <= next->first) {
        pairs.emplace_back(sites[index - 1], sites[index]);
        between.push_back({{previous->second, next->first}});
      }
    }
    for (const CallExpr *site : sites) {
      const Stmt *loop = innermost_loop(site);
      const Stmt *body = loop == nullptr ? nullptr : loop_body(loop);
      const auto site_range = node_range(site);
      const auto body_range = body == nullptr ? std::nullopt : node_range(body);
      if (!body_range || !site_range || site_range->first < body_range->first ||
          site_range->second > body_range->second) {
        continue;
      }
      bool shared_domain = false;
      for (const CallExpr *other : sites) {
        const auto other_range =
            other == site ? std::nullopt : node_range(other);
        if (other_range && body_range->first <= other_range->first &&
            other_range->second <= body_range->second) {
          shared_domain = true;
        }
      }
      if (shared_domain) {
        continue;
      }
      pairs.emplace_back(site, site);
      between.push_back({{body_range->first, site_range->first},
                         {site_range->second, body_range->second}});
    }

    const std::string helper_name = helper->getQualifiedNameAsString();
    static const char *const kinds[] = {"written", "addressed", "rebound"};
    for (size_t index = 0; index < pairs.size(); ++index) {
      const auto &[previous, next] = pairs[index];
      for (const ParmVarDecl *parameter : parameters) {
        const unsigned position = parameter->getFunctionScopeIndex();
        if (position >= previous->getNumArgs() ||
            position >= next->getNumArgs()) {
          continue;
        }
        const auto *carried_in = llvm::dyn_cast<DeclRefExpr>(
            previous->getArg(position)->IgnoreParenImpCasts());
        const auto *carried_out = llvm::dyn_cast<DeclRefExpr>(
            next->getArg(position)->IgnoreParenImpCasts());
        if (carried_out == nullptr) {
          // The domain is re-entered on a tensor built after the previous
          // domain exited, so the entry can never be the previous exit.
          return "intervened_domain_activation: " + helper_name +
                 " is re-entered with " +
                 evidenceText(next->getArg(position), sm, lang) +
                 " instead of the previous domain's exit";
        }
        if (carried_in == nullptr) {
          continue;
        }
        const auto *carrier = llvm::cast<VarDecl>(carried_out->getDecl());
        if (carried_in->getDecl() != carrier) {
          return "intervened_domain_activation: " + helper_name +
                 "'s carrier changes from " +
                 carried_in->getDecl()->getNameAsString() + " to " +
                 carrier->getNameAsString() + " between invocations";
        }
        // The statements holding the two invocations are not between them:
        // `carrier = helper(carrier)` is the handoff itself, not an
        // intervention on it.
        const Stmt *handoffs[2] = {enclosingBlockStatement(previous, context),
                                   enclosingBlockStatement(next, context)};
        // A write behind a constant-false condition never executes, so it
        // cannot change the handoff and is not intervention evidence.
        const auto constant_false = [](const Expr *condition) {
          if (condition == nullptr) {
            return false;
          }
          const Expr *normalized = condition->IgnoreParenImpCasts();
          if (const auto *boolean =
                  llvm::dyn_cast<clang::CXXBoolLiteralExpr>(normalized)) {
            return !boolean->getValue();
          }
          if (const auto *integer =
                  llvm::dyn_cast<clang::IntegerLiteral>(normalized)) {
            return integer->getValue().isZero();
          }
          return false;
        };
        const auto dead_branch = [&context, &constant_false](const Stmt *node) {
          const Stmt *current = node;
          for (unsigned depth = 0; depth < 64; ++depth) {
            const auto parents = context.getParents(*current);
            if (parents.empty()) {
              return false;
            }
            const Stmt *parent = parents[0].get<Stmt>();
            if (parent == nullptr) {
              return false;
            }
            if (const auto *conditional = llvm::dyn_cast<IfStmt>(parent)) {
              if (current == conditional->getThen() &&
                  constant_false(conditional->getCond())) {
                return true;
              }
              if (current == conditional->getElse()) {
                const Expr *condition =
                    conditional->getCond()->IgnoreParenImpCasts();
                if (const auto *boolean =
                        llvm::dyn_cast<clang::CXXBoolLiteralExpr>(condition)) {
                  if (boolean->getValue()) {
                    return true;
                  }
                }
                if (const auto *integer =
                        llvm::dyn_cast<clang::IntegerLiteral>(condition)) {
                  if (!integer->getValue().isZero()) {
                    return true;
                  }
                }
              }
            }
            if (const auto *loop = llvm::dyn_cast<ForStmt>(parent)) {
              if (current == loop->getBody() &&
                  constant_false(loop->getCond())) {
                return true;
              }
            }
            if (const auto *loop = llvm::dyn_cast<clang::WhileStmt>(parent)) {
              if (current == loop->getBody() &&
                  constant_false(loop->getCond())) {
                return true;
              }
            }
            current = parent;
          }
          return false;
        };
        for (const carrier_intervention &intervention : interventions.found) {
          if (intervention.variable != carrier ||
              dead_branch(intervention.node)) {
            continue;
          }
          const Stmt *statement =
              enclosingBlockStatement(intervention.node, context);
          if (statement != nullptr &&
              (statement == handoffs[0] || statement == handoffs[1])) {
            continue;
          }
          const bool in_between = std::any_of(
              between[index].begin(), between[index].end(),
              [&intervention](const region &range) {
                return range.first < intervention.offset &&
                       intervention.offset < range.second;
              });
          if (!in_between) {
            continue;
          }
          return "intervened_domain_activation: " + carrier->getNameAsString() +
                 " is " + kinds[static_cast<int>(intervention.kind)] +
                 " between " + helper_name + " invocations: " +
                 evidenceText(statement, sm, lang);
        }
      }
    }
  }
  return std::nullopt;
}

// Whether every delegated visit domain carries block-boundary markers in
// the positions the generator emits: a begin marker immediately before the
// domain's snapshot, a terminal end marker as the loop body's last
// statement, and an end marker immediately before every loop-level
// `continue`. One transform annotates the constructor's domains and the
// helper bodies those domains call, so constructor markers alone do not
// prove idempotence: a half-applied transform (constructor pairs without
// the helper pairs) would pass, and its helper would then emit duplicate or
// missing ordinals the stage validator rejects. A marker that merely exists
// somewhere in the body proves nothing about the ordinal each exit records,
// so a missing or displaced marker refuses instead.
bool delegatedDomainsAnnotated(const CompoundStmt *constructor_body,
                               const SourceManager &sm, ASTContext &context) {
  if (constructor_body == nullptr) {
    return true;
  }
  const delegated_helpers helpers =
      delegatedHelperFunctions(constructor_body, sm);
  const auto marker_call = [](const Stmt *statement, llvm::StringRef name) {
    const auto *expression = llvm::dyn_cast<clang::Expr>(statement);
    if (expression == nullptr) {
      return false;
    }
    const auto *call = llvm::dyn_cast<CallExpr>(
        expression->IgnoreParenImpCasts());
    if (call == nullptr) {
      return false;
    }
    const auto *callee =
        llvm::dyn_cast_or_null<FunctionDecl>(call->getDirectCallee());
    return callee != nullptr && callee->getNameAsString() == name;
  };
  const auto collect = [&](const Stmt *scope) {
    for (const ForStmt *loop : visitCandidateLoops(scope)) {
      const auto *body = llvm::dyn_cast_or_null<CompoundStmt>(loop->getBody());
      if (body == nullptr || !isLayerDomainLoop(loop)) {
        continue;
      }
      const VarDecl *counter = nullptr;
      const DeclRefExpr *activation = nullptr;
      const UnaryOperator *increment = nullptr;
      const Stmt *snapshot = nullptr;
      for (const Stmt *statement : body->body()) {
        if (visitSnapshotAssignment(statement, &counter, &activation,
                                    &increment) != nullptr) {
          snapshot = statement;
          break;
        }
      }
      if (snapshot == nullptr) {
        continue;
      }
      const auto &statements = body->body();
      const auto at = std::find(statements.begin(), statements.end(), snapshot);
      // The delegated generator emits the begin marker immediately before the
      // domain's snapshot; the ordinary layer-loop generator emits it at body
      // entry, ahead of any declaration the body opens with. Either placement
      // belongs to this domain, so both are current; a marker after the
      // snapshot, or a body with neither, is a displaced or missing pair.
      const bool begins_here =
          at != statements.begin() && marker_call(*(at - 1), "begin_block");
      const bool begins_at_entry =
          marker_call(*statements.begin(), "begin_block");
      if (!begins_here && !begins_at_entry) {
        return false;
      }
      const Stmt *last_statement = nullptr;
      for (const Stmt *statement : statements) {
        last_statement = statement;
      }
      if (last_statement == nullptr ||
          !marker_call(last_statement, "end_block")) {
        return false;
      }
      ExitVisitor exits(context, loop);
      exits.TraverseStmt(const_cast<CompoundStmt *>(body));
      for (const ContinueStmt *statement : exits.continues) {
        const auto parents = context.getParents(*statement);
        if (parents.size() != 1) {
          return false;
        }
        const auto *compound = parents[0].get<CompoundStmt>();
        if (compound == nullptr) {
          return false;
        }
        const auto &siblings = compound->body();
        const auto position =
            std::find(siblings.begin(), siblings.end(), statement);
        if (position == siblings.begin() ||
            !marker_call(*(position - 1), "end_block")) {
          return false;
        }
      }
    }
    return true;
  };
  for (const auto &[helper_body, helper_function] : helpers.functions) {
    (void)helper_function;
    if (!collect(helper_body)) {
      return false;
    }
  }
  return collect(constructor_body);
}

class FactVisitor final : public RecursiveASTVisitor<FactVisitor> {
public:
  bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }
  bool VisitCallExpr(CallExpr *call) {
    const auto *callee = directCallee(call);
    if (callee == nullptr) {
      return true;
    }
    const std::string name = callee->getNameAsString();
    calls[name].push_back(call);
    return true;
  }

  bool VisitForStmt(ForStmt *loop) {
    const auto *init = llvm::dyn_cast_or_null<clang::DeclStmt>(loop->getInit());
    if (init == nullptr || !init->isSingleDecl()) {
      return true;
    }
    const auto *variable = llvm::dyn_cast<VarDecl>(init->getSingleDecl());
    const auto *condition =
        llvm::dyn_cast_or_null<BinaryOperator>(loop->getCond());
    if (variable == nullptr || !variable->hasInit() || condition == nullptr ||
        condition->getOpcode() != clang::BO_LT) {
      return true;
    }
    if (!containsName(condition->getLHS(), variable->getNameAsString()) ||
        (!containsLayerBound(condition->getRHS()) &&
         !containsName(condition->getRHS(), "il_end"))) {
      return true;
    }
    layer_loops.push_back(loop);
    return true;
  }

  bool VisitDeclRefExpr(DeclRefExpr *ref) {
    has_stage_filter |= ref->getDecl()->getNameAsString() == "stage_filter";
    return true;
  }

  std::map<std::string, std::vector<const CallExpr *>> calls;
  std::vector<const ForStmt *> layer_loops;
  bool has_stage_filter = false;
};

bool isCallbackOnly(const Stmt *statement) {
  class Visitor final : public RecursiveASTVisitor<Visitor> {
  public:
    bool TraverseLambdaExpr(clang::LambdaExpr *) {
      valid_ = false;
      return false;
    }

    bool VisitCallExpr(CallExpr *call) {
      const auto *callee = directCallee(call);
      if (callee == nullptr || callee->getNameAsString() != "cb") {
        valid_ = false;
        return false;
      }
      saw_callback_ = true;
      return true;
    }

    bool VisitBinaryOperator(BinaryOperator *binary) {
      if (binary->isAssignmentOp()) {
        valid_ = false;
        return false;
      }
      return true;
    }

    bool valid() const { return valid_ && saw_callback_; }

  private:
    bool valid_ = true;
    bool saw_callback_ = false;
  } visitor;
  visitor.TraverseStmt(const_cast<Stmt *>(statement));
  return visitor.valid();
}

std::vector<const BinaryOperator *> assignmentsTo(const Stmt *root,
                                                  llvm::StringRef variable) {
  class AssignmentVisitor final
      : public RecursiveASTVisitor<AssignmentVisitor> {
  public:
    AssignmentVisitor(llvm::StringRef variable,
                      std::vector<const BinaryOperator *> &results)
        : variable_(variable), results_(results) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitBinaryOperator(BinaryOperator *binary) {
      if (!binary->isAssignmentOp()) {
        return true;
      }
      const auto lhs = referencedName(binary->getLHS());
      if (lhs && *lhs == variable_) {
        results_.push_back(binary);
      }
      return true;
    }

  private:
    llvm::StringRef variable_;
    std::vector<const BinaryOperator *> &results_;
  };

  std::vector<const BinaryOperator *> assignments;
  AssignmentVisitor visitor(variable, assignments);
  visitor.TraverseStmt(const_cast<Stmt *>(root));
  return assignments;
}

std::optional<HyperconnectionPrelude>
hyperconnectionPrelude(const CompoundStmt *constructor_body,
                       const ForStmt *loop, const Stmt *embedding_statement,
                       llvm::StringRef embedding_activation,
                       llvm::StringRef carried, const SourceManager &sm,
                       const clang::LangOptions &lang) {
  if (embedding_activation == carried) {
    return std::nullopt;
  }
  const auto loop_offset = fileOffset(loop->getBeginLoc(), sm);
  if (!loop_offset) {
    return std::nullopt;
  }

  const VarDecl *carried_decl = nullptr;
  class DeclVisitor final : public RecursiveASTVisitor<DeclVisitor> {
  public:
    DeclVisitor(llvm::StringRef carried, uint64_t loop_offset,
                const SourceManager &sm, const VarDecl *&result)
        : carried_(carried), loop_offset_(loop_offset), sm_(sm),
          result_(result) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitVarDecl(VarDecl *decl) {
      const auto offset = fileOffset(decl->getBeginLoc(), sm_);
      // The carried activation may be declared without an initializer; its
      // first assignment then defines it (upstream xing4-0). Uniqueness is
      // still required, so shadowed declarations are refused.
      if (decl->getName() == carried_ && offset && *offset < loop_offset_) {
        result_ = result_ == nullptr ? decl : nullptr;
        ambiguous_ |= result_ == nullptr;
      }
      return true;
    }

    bool ambiguous() const { return ambiguous_; }

  private:
    llvm::StringRef carried_;
    uint64_t loop_offset_;
    const SourceManager &sm_;
    const VarDecl *&result_;
    bool ambiguous_ = false;
  } decl_visitor(carried, *loop_offset, sm, carried_decl);
  decl_visitor.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  if (decl_visitor.ambiguous() || carried_decl == nullptr) {
    return std::nullopt;
  }

  const BinaryOperator *repeat_assignment = nullptr;
  const CallExpr *repeat_call = nullptr;
  bool repeat_is_initializer = false;

  const auto is_repeat_call = [&](const Expr *expression,
                                  llvm::StringRef input) -> const CallExpr * {
    const auto *call =
        llvm::dyn_cast<CallExpr>(expression->IgnoreParenImpCasts());
    const auto *callee = call == nullptr ? nullptr : directCallee(call);
    if (callee == nullptr || callee->getNameAsString() != "ggml_repeat_4d" ||
        call->getNumArgs() != 6 ||
        sourceText(call->getArg(5)->getSourceRange(), sm, lang) != "1" ||
        !containsName(call->getArg(1), input)) {
      return nullptr;
    }
    return call;
  };

  if (const auto *initializer = carried_decl->getInit()) {
    if (const auto *call = is_repeat_call(initializer, embedding_activation)) {
      repeat_call = call;
      repeat_is_initializer = true;
    }
  }
  // An uninitialized carried declaration is defined by its first assignment.
  // That assignment must derive the carried activation from the embedding
  // itself, and the proven repeat must follow it. An initialized declaration
  // keeps the stricter shape where every pre-loop assignment is the repeat.
  const BinaryOperator *defining_assignment = nullptr;
  for (const BinaryOperator *assignment :
       assignmentsTo(constructor_body, carried)) {
    const auto offset = fileOffset(assignment->getBeginLoc(), sm);
    if (!offset || *offset >= *loop_offset) {
      continue;
    }
    if (repeat_is_initializer) {
      // A second derivation of the carried activation would break the proof.
      return std::nullopt;
    }
    const auto *call = is_repeat_call(assignment->getRHS(), carried);
    if (call == nullptr) {
      if (carried_decl->getInit() != nullptr || defining_assignment != nullptr ||
          repeat_call != nullptr ||
          !containsName(assignment->getRHS(), embedding_activation)) {
        return std::nullopt;
      }
      defining_assignment = assignment;
      continue;
    }
    if (repeat_call != nullptr) {
      return std::nullopt;
    }
    repeat_assignment = assignment;
    repeat_call = call;
  }
  if (repeat_call == nullptr) {
    return std::nullopt;
  }
  const Stmt *repeat_statement =
      directChildContaining(constructor_body, repeat_call, sm, lang);
  if (repeat_statement == nullptr) {
    return std::nullopt;
  }

  HyperconnectionPrelude result;
  result.carried_decl = carried_decl;
  result.repeat_assignment = repeat_assignment;
  result.repeat_statement = repeat_statement;
  result.repeat_call = repeat_call;
  result.repeat_is_initializer = repeat_is_initializer;
  const auto embedding_range =
      tokenRange(embedding_statement->getSourceRange(), sm, lang);
  const auto repeat_range =
      tokenRange(repeat_statement->getSourceRange(), sm, lang);
  if (!embedding_range || !repeat_range) {
    return std::nullopt;
  }
  const uint64_t embedding_end =
      embedding_range->first + embedding_range->second;
  for (const Stmt *statement : constructor_body->body()) {
    const auto statement_range =
        tokenRange(statement->getSourceRange(), sm, lang);
    if (!statement_range || statement == repeat_statement ||
        statement_range->first < embedding_end ||
        statement_range->first >= repeat_range->first ||
        !containsName(statement, embedding_activation)) {
      continue;
    }
    if (statement == defining_assignment) {
      continue;
    }
    std::optional<std::pair<uint64_t, uint64_t>> carried_init_range;
    if (carried_decl->getInit() != nullptr) {
      carried_init_range =
          tokenRange(carried_decl->getInit()->getSourceRange(), sm, lang);
    }
    if (carried_init_range &&
        statement_range->first <= carried_init_range->first &&
        statement_range->first + statement_range->second >=
            carried_init_range->first + carried_init_range->second) {
      continue;
    }
    result.embedding_prelude_statements.push_back(statement);
  }
  result.width = sourceText(repeat_call->getArg(2)->getSourceRange(), sm, lang);
  result.multiplicity =
      sourceText(repeat_call->getArg(3)->getSourceRange(), sm, lang);
  result.tokens =
      sourceText(repeat_call->getArg(4)->getSourceRange(), sm, lang);
  if (result.width.empty() || result.multiplicity.empty() ||
      result.tokens.empty()) {
    return std::nullopt;
  }
  return result;
}

// Find the file-local static helper the builder uses to view one 2D slice of
// a 3D activation tensor. The helper is recognized by its shape: a static
// free function taking (ggml_context *, ggml_tensor *, index) whose body
// performs a ggml_view_2d. Returns nullopt unless exactly one such helper is
// referenced, so irregular builders are refused instead of guessed at.
std::optional<std::string>
viewSliceHelper(const CompoundStmt *constructor_body, const SourceManager &sm) {
  std::string found;
  bool ambiguous = false;
  class SliceHelperVisitor final : public RecursiveASTVisitor<SliceHelperVisitor> {
  public:
    SliceHelperVisitor(const SourceManager &sm, std::string &found,
                       bool &ambiguous)
        : sm_(sm), found_(found), ambiguous_(ambiguous) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitCallExpr(CallExpr *call) {
      const auto *callee = directCallee(call);
      if (callee == nullptr || call->getNumArgs() != 3 ||
          callee->getNumParams() != 3) {
        return true;
      }
      if (callee->getStorageClass() != clang::SC_Static ||
          !callee->getDeclContext()->isFileContext()) {
        return true;
      }
      const FunctionDecl *definition = nullptr;
      if (!callee->hasBody(definition) || definition == nullptr ||
          !containsName(definition->getBody(), "ggml_view_2d")) {
        return true;
      }
      const auto name = callee->getNameAsString();
      if (found_.empty()) {
        found_ = name;
      } else if (found_ != name) {
        ambiguous_ = true;
      }
      return true;
    }

  private:
    const SourceManager &sm_;
    std::string &found_;
    bool &ambiguous_;
  } visitor(sm, found, ambiguous);
  visitor.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  if (ambiguous || found.empty()) {
    return std::nullopt;
  }
  return found;
}

std::optional<AltupPrelude>
altupPrelude(const CompoundStmt *constructor_body, const ForStmt *loop,
             llvm::StringRef activation, llvm::StringRef carried,
             const SourceManager &sm, const clang::LangOptions &lang) {
  if (activation != carried || !containsName(constructor_body, "i_altup_act")) {
    return std::nullopt;
  }
  const auto loop_offset = fileOffset(loop->getBeginLoc(), sm);
  if (!loop_offset) {
    return std::nullopt;
  }

  const CallExpr *repeat = nullptr;
  class RepeatVisitor final : public RecursiveASTVisitor<RepeatVisitor> {
  public:
    RepeatVisitor(llvm::StringRef activation, uint64_t loop_offset,
                  const SourceManager &sm, const CallExpr *&result)
        : activation_(activation), loop_offset_(loop_offset), sm_(sm),
          result_(result) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitCallExpr(CallExpr *call) {
      const auto *callee = directCallee(call);
      const auto offset = fileOffset(call->getBeginLoc(), sm_);
      if (callee == nullptr || callee->getNameAsString() != "ggml_repeat_4d" ||
          call->getNumArgs() != 6 || !offset || *offset >= loop_offset_ ||
          !containsName(call->getArg(1), activation_)) {
        return true;
      }
      result_ = result_ == nullptr ? call : nullptr;
      ambiguous_ |= result_ == nullptr;
      return true;
    }

    bool ambiguous() const { return ambiguous_; }

  private:
    llvm::StringRef activation_;
    uint64_t loop_offset_;
    const SourceManager &sm_;
    const CallExpr *&result_;
    bool ambiguous_ = false;
  } repeat_visitor(activation, *loop_offset, sm, repeat);
  repeat_visitor.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  if (repeat_visitor.ambiguous() || repeat == nullptr) {
    return std::nullopt;
  }

  const Stmt *direct =
      directChildContaining(constructor_body, repeat, sm, lang);
  const auto *statement = llvm::dyn_cast_or_null<CompoundStmt>(direct);
  if (statement == nullptr || !containsName(statement, "ggml_concat")) {
    return std::nullopt;
  }

  const Expr *count_expression = repeat->getArg(4)->IgnoreParenImpCasts();
  const auto *count_subtract = llvm::dyn_cast<BinaryOperator>(count_expression);
  if (count_subtract == nullptr ||
      count_subtract->getOpcode() != clang::BO_Sub) {
    return std::nullopt;
  }
  const auto count = referencedName(count_subtract->getLHS());
  const auto *one = llvm::dyn_cast<clang::IntegerLiteral>(
      count_subtract->getRHS()->IgnoreParenImpCasts());
  if (!count || one == nullptr || one->getValue() != 1) {
    return std::nullopt;
  }

  AltupPrelude result;
  result.statement = statement;
  result.repeat_call = repeat;
  result.width = sourceText(repeat->getArg(2)->getSourceRange(), sm, lang);
  result.tokens = sourceText(repeat->getArg(3)->getSourceRange(), sm, lang);
  result.count = *count;
  if (result.width.empty() || result.tokens.empty() || result.count.empty()) {
    return std::nullopt;
  }
  // The altup stage boundary and per-layer projection fallback must slice the
  // carried activation with the builder's own view helper. Discover its name
  // from the constructor body; a builder without one is not transformable.
  const auto slice_helper = viewSliceHelper(constructor_body, sm);
  if (!slice_helper) {
    return std::nullopt;
  }
  result.slice_helper = *slice_helper;
  return result;
}

std::optional<PerLayerTokenProjection>
perLayerTokenProjection(const CompoundStmt *constructor_body,
                        const ForStmt *loop, llvm::StringRef activation,
                        const FactVisitor &facts, ASTContext &context,
                        const SourceManager &sm,
                        const clang::LangOptions &lang) {
  const auto loop_offset = fileOffset(loop->getBeginLoc(), sm);
  if (!loop_offset || facts.calls.count("project_per_layer_inputs") == 0 ||
      facts.calls.count("build_inp_per_layer") == 0) {
    return std::nullopt;
  }
  const auto &project_calls = facts.calls.at("project_per_layer_inputs");
  const auto &build_calls = facts.calls.at("build_inp_per_layer");
  if (project_calls.size() != 1 || build_calls.size() != 1 ||
      project_calls.front()->getNumArgs() < 2 ||
      !containsName(project_calls.front()->getArg(0), activation)) {
    return std::nullopt;
  }
  const auto project_offset =
      fileOffset(project_calls.front()->getBeginLoc(), sm);
  const auto build_offset = fileOffset(build_calls.front()->getBeginLoc(), sm);
  if (!project_offset || !build_offset || *project_offset >= *loop_offset ||
      *build_offset >= *loop_offset || *build_offset > *project_offset) {
    return std::nullopt;
  }
  const Stmt *build_statement =
      directChildContaining(constructor_body, build_calls.front(), sm, lang);
  const auto *owner = llvm::dyn_cast_or_null<IfStmt>(build_statement);
  const auto variable = assignedName(build_calls.front(), context);
  if (build_statement == nullptr || !variable) {
    return std::nullopt;
  }
  return PerLayerTokenProjection{build_calls.front(), project_calls.front(),
                                 build_statement, owner, *variable};
}

std::optional<RangeAwareInput>
rangeAwareInput(const CompoundStmt *constructor_body, const ForStmt *loop,
                const CompoundStmt *loop_body, const FactVisitor &facts,
                llvm::StringRef build_name, llvm::StringRef layer_predicate,
                ASTContext &context, const SourceManager &sm,
                const clang::LangOptions &lang) {
  const auto calls = facts.calls.find(build_name.str());
  if (calls == facts.calls.end() || calls->second.size() != 1 ||
      !containsName(loop_body, layer_predicate)) {
    return std::nullopt;
  }
  const CallExpr *call = calls->second.front();
  const auto call_offset = fileOffset(call->getBeginLoc(), sm);
  const auto loop_offset = fileOffset(loop->getBeginLoc(), sm);
  const auto variable = assignedName(call, context);
  if (!call_offset || !loop_offset || *call_offset >= *loop_offset ||
      !variable || !containsName(loop_body, *variable)) {
    return std::nullopt;
  }
  const Stmt *statement =
      directChildContaining(constructor_body, call, sm, lang);
  if (statement == nullptr) {
    return std::nullopt;
  }
  return RangeAwareInput{call, statement, *variable};
}

std::optional<RwkvFirstValue>
rwkvFirstValue(const CompoundStmt *constructor_body,
               const CompoundStmt *loop_body, const FactVisitor &facts,
               const SourceManager &sm, const clang::LangOptions &lang) {
  const auto calls = facts.calls.find("build_rwkv7_time_mix");
  if (calls == facts.calls.end() || calls->second.size() != 1 ||
      calls->second.front()->getNumArgs() < 4) {
    return std::nullopt;
  }
  const CallExpr *call = calls->second.front();
  const auto variable = referencedName(call->getArg(3));
  if (!variable) {
    return std::nullopt;
  }

  const VarDecl *declaration = nullptr;
  class DeclarationVisitor final
      : public RecursiveASTVisitor<DeclarationVisitor> {
  public:
    DeclarationVisitor(llvm::StringRef variable, const VarDecl *&result)
        : variable_(variable), result_(result) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitVarDecl(VarDecl *candidate) {
      if (candidate->getName() != variable_) {
        return true;
      }
      if (result_ != nullptr) {
        ambiguous_ = true;
      } else {
        result_ = candidate;
      }
      return true;
    }

    bool ambiguous() const { return ambiguous_; }

  private:
    llvm::StringRef variable_;
    const VarDecl *&result_;
    bool ambiguous_ = false;
  } declaration_visitor(*variable, declaration);
  declaration_visitor.TraverseStmt(
      const_cast<CompoundStmt *>(constructor_body));
  if (declaration_visitor.ambiguous() || declaration == nullptr ||
      !declaration->hasInit() ||
      sourceText(declaration->getInit()->getSourceRange(), sm, lang) !=
          "nullptr") {
    return std::nullopt;
  }

  const Stmt *time_mix_statement =
      directChildContaining(loop_body, call, sm, lang);
  if (time_mix_statement == nullptr) {
    return std::nullopt;
  }
  const Stmt *next_statement = nullptr;
  bool found = false;
  for (const Stmt *statement : loop_body->body()) {
    if (found) {
      next_statement = statement;
      break;
    }
    found = statement == time_mix_statement;
  }
  if (!found || next_statement == nullptr) {
    return std::nullopt;
  }
  return RwkvFirstValue{call, time_mix_statement, next_statement, *variable};
}

std::vector<const IfStmt *> stageZeroSidebands(const CompoundStmt *loop_body,
                                               llvm::StringRef loop_var) {
  class Visitor final : public RecursiveASTVisitor<Visitor> {
  public:
    Visitor(llvm::StringRef loop_var, std::vector<const IfStmt *> &results)
        : loop_var_(loop_var), results_(results) {}

    bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

    bool VisitIfStmt(IfStmt *statement) {
      if (containsName(statement->getCond(), loop_var_) &&
          containsName(statement, "t_inp_embd")) {
        results_.push_back(statement);
      }
      return true;
    }

  private:
    llvm::StringRef loop_var_;
    std::vector<const IfStmt *> &results_;
  };

  std::vector<const IfStmt *> results;
  Visitor visitor(loop_var, results);
  visitor.TraverseStmt(const_cast<CompoundStmt *>(loop_body));
  return results;
}

std::vector<const IfStmt *> stageZeroEmbeddingModeChecks(
    const CompoundStmt *constructor_body, const Stmt *embedding_statement,
    const ForStmt *loop, llvm::StringRef carried, const SourceManager &sm,
    const clang::LangOptions &lang) {
  const auto embedding_range =
      tokenRange(embedding_statement->getSourceRange(), sm, lang);
  const auto loop_offset = fileOffset(loop->getBeginLoc(), sm);
  if (!embedding_range || !loop_offset) {
    return {};
  }
  const uint64_t embedding_end =
      embedding_range->first + embedding_range->second;
  std::vector<const IfStmt *> results;
  for (const Stmt *statement : constructor_body->body()) {
    const auto statement_offset = fileOffset(statement->getBeginLoc(), sm);
    const auto *conditional = llvm::dyn_cast<IfStmt>(statement);
    if (conditional == nullptr || !statement_offset ||
        *statement_offset < embedding_end ||
        *statement_offset >= *loop_offset) {
      continue;
    }
    const std::string text = sourceText(statement->getSourceRange(), sm, lang);
    if (llvm::StringRef(text).contains("ubatch.embd") &&
        assignmentsTo(conditional, carried).empty()) {
      results.push_back(conditional);
    }
  }
  return results;
}

bool addReplace(std::vector<Edit> &edits, llvm::StringRef kind,
                llvm::StringRef file, clang::SourceRange range,
                llvm::StringRef replacement, const SourceManager &sm,
                const clang::LangOptions &lang) {
  const auto bytes = tokenRange(range, sm, lang);
  if (!bytes) {
    return false;
  }
  edits.push_back(Edit{kind.str(), file.str(), bytes->first, bytes->second,
                       replacement.str()});
  return true;
}

bool addInsert(std::vector<Edit> &edits, llvm::StringRef kind,
               llvm::StringRef file, SourceLocation location,
               llvm::StringRef text, const SourceManager &sm) {
  const auto offset = fileOffset(location, sm);
  if (!offset) {
    return false;
  }
  edits.push_back(Edit{kind.str(), file.str(), *offset, 0, text.str()});
  return true;
}

bool nonOverlapping(std::vector<Edit> edits) {
  std::sort(edits.begin(), edits.end(),
            [](const Edit &left, const Edit &right) {
              return std::tie(left.file, left.offset, left.length) <
                     std::tie(right.file, right.offset, right.length);
            });
  for (size_t i = 1; i < edits.size(); ++i) {
    if (edits[i - 1].file != edits[i].file) {
      continue;
    }
    if (edits[i - 1].offset == edits[i].offset ||
        edits[i - 1].offset + edits[i - 1].length > edits[i].offset) {
      return false;
    }
  }
  return true;
}

// A builder constructor may keep only the final projection and delegate the
// decoder body to a same-class member helper (for example
// `<model>::graph::graph` -> `<model>::graph::build_backbone`). Identify that
// helper from the token embedding producer it owns so the stage rewrite
// analyses and edits the helper's body rather than the thin constructor.
class HelperCallVisitor final : public RecursiveASTVisitor<HelperCallVisitor> {
public:
  bool TraverseLambdaExpr(clang::LambdaExpr *) { return true; }

  bool VisitCallExpr(CallExpr *call) {
    calls_.push_back(call);
    return true;
  }

  const std::vector<const CallExpr *> &calls() const { return calls_; }

private:
  std::vector<const CallExpr *> calls_;
};

// A token table returned by a call, directly or through the initializer of
// the local it names, has unproven provenance: the helper may return this
// model's table or another context's. Such a gather is not an embedding proof.
bool tableFromCall(const Expr *table) {
  if (table == nullptr) {
    return false;
  }
  table = table->IgnoreParenImpCasts();
  if (const auto *ref = llvm::dyn_cast<DeclRefExpr>(table)) {
    const auto *local = llvm::dyn_cast<VarDecl>(ref->getDecl());
    if (local == nullptr || !local->isLocalVarDecl() || !local->hasInit()) {
      return false;
    }
    table = local->getInit()->IgnoreParenImpCasts();
  }
  return llvm::isa<CallExpr>(table);
}

// True when the statement sequence owns exactly one token embedding producer,
// the same condition the decoder analysis proves for its rewrite target.
bool ownsTokenEmbeddingProducer(const Stmt *body) {
  if (body == nullptr) {
    return false;
  }
  HelperCallVisitor visitor;
  visitor.TraverseStmt(const_cast<Stmt *>(body));
  size_t embedding_calls = 0;
  size_t token_gathers = 0;
  for (const CallExpr *call : visitor.calls()) {
    const FunctionDecl *callee = directCallee(call);
    if (callee == nullptr) {
      continue;
    }
    const std::string name = callee->getNameAsString();
    if (name == "build_inp_embd") {
      if (call->getNumArgs() > 0) {
        ++embedding_calls;
      }
      continue;
    }
    if (name == "ggml_get_rows" && call->getNumArgs() >= 2 &&
        containsName(call->getArg(1), "tok_embd")) {
      if (tableFromCall(call->getArg(1))) {
        return false;
      }
      ++token_gathers;
    }
  }
  if (embedding_calls > 0) {
    return embedding_calls == 1;
  }
  return token_gathers == 1;
}

// True when `target` is `owner` or one of its base classes. The base chain is
// walked structurally because a lookup through the DeclContext does not see
// inherited members.
bool declaredInClassHierarchy(const clang::CXXRecordDecl *owner,
                              const clang::CXXRecordDecl *target) {
  if (owner == nullptr || target == nullptr) {
    return false;
  }
  if (owner->getCanonicalDecl() == target->getCanonicalDecl()) {
    return true;
  }
  const clang::CXXRecordDecl *definition = owner->getDefinition();
  if (definition == nullptr) {
    return false;
  }
  for (const auto & base : definition->bases()) {
    if (declaredInClassHierarchy(base.getType()->getAsCXXRecordDecl(),
                                 target)) {
      return true;
    }
  }
  return false;
}

// Resolve the single same-class member helper that owns the constructor's
// decoder body. Only callees reached from the constructor body are inspected,
// so the evidence stays local to the translation unit. Anything else keeps the
// constructor body and the existing refusal paths.
const CompoundStmt *
delegatedDecoderBody(const CXXConstructorDecl *constructor,
                     const CompoundStmt *constructor_body) {
  if (constructor == nullptr || constructor_body == nullptr) {
    return nullptr;
  }
  if (ownsTokenEmbeddingProducer(constructor_body)) {
    return nullptr;
  }
  const clang::CXXRecordDecl *owner = constructor->getParent();
  if (owner == nullptr) {
    return nullptr;
  }
  HelperCallVisitor visitor;
  visitor.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  std::vector<const CompoundStmt *> candidates;
  for (const CallExpr *call : visitor.calls()) {
    const FunctionDecl *callee = directCallee(call);
    if (callee == nullptr || !callee->hasBody()) {
      continue;
    }
    // The helper belongs to the constructor's class or to a base class of it,
    // so a derived builder that reuses an inherited decoder body resolves to
    // the same translation unit as the class that declares it.
    if (!declaredInClassHierarchy(
            owner, llvm::dyn_cast_or_null<clang::CXXRecordDecl>(
                       callee->getParent()))) {
      continue;
    }
    const auto *callee_body =
        llvm::dyn_cast<CompoundStmt>(callee->getBody());
    if (callee_body == nullptr ||
        !ownsTokenEmbeddingProducer(callee_body)) {
      continue;
    }
    if (std::find(candidates.begin(), candidates.end(), callee_body) ==
        candidates.end()) {
      candidates.push_back(callee_body);
    }
  }
  return candidates.size() == 1 ? candidates.front() : nullptr;
}

// A class may define several same-named constructor overloads (for example a
// full builder and a helper-only `no_build` variant). Report the parameter
// types so every declaration keeps a distinct identity in the report.
std::string constructorIdentity(const CXXConstructorDecl *constructor) {
  std::string identity = constructor->getQualifiedNameAsString();
  identity += "(";
  for (unsigned index = 0; index < constructor->getNumParams(); ++index) {
    if (index != 0) {
      identity += ", ";
    }
    identity += constructor->getParamDecl(index)->getType().getAsString();
  }
  identity += ")";
  return identity;
}

// A decoder-body delegate returns the graph's hidden state, so its declared
// return type is a graph tensor. Void hierarchy callbacks (for example
// llm_graph_context::cb) only label nodes and own no decoder body.
bool producesGraphTensor(const FunctionDecl *callee) {
  if (callee == nullptr) {
    return false;
  }
  const clang::QualType result = callee->getReturnType();
  if (result.isNull() || !result->isPointerType()) {
    return false;
  }
  const clang::TagDecl *pointee = result->getPointeeType()->getAsTagDecl();
  return pointee != nullptr && pointee->getName() == "ggml_tensor";
}

// True when the constructor owns no token embedding producer and reaches
// exactly one member of its class hierarchy that is declared, but not defined,
// in this translation unit. Its decoder body therefore lives in the file that
// declares the class; that file's own builder owns the block annotations.
bool delegatesRemoteDecoderBody(const CXXConstructorDecl *constructor,
                                const CompoundStmt *constructor_body) {
  if (constructor == nullptr || constructor_body == nullptr) {
    return false;
  }
  if (ownsTokenEmbeddingProducer(constructor_body)) {
    return false;
  }
  const clang::CXXRecordDecl *owner = constructor->getParent();
  if (owner == nullptr || !owner->hasDefinition()) {
    return false;
  }
  HelperCallVisitor visitor;
  visitor.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));
  std::set<const FunctionDecl *> remotes;
  for (const CallExpr *call : visitor.calls()) {
    const FunctionDecl *callee = directCallee(call);
    if (callee == nullptr || callee->hasBody() ||
        !producesGraphTensor(callee)) {
      continue;
    }
    const auto *callee_record =
        llvm::dyn_cast_or_null<clang::CXXRecordDecl>(callee->getParent());
    // Shared graph helpers are declared on llm_graph_context and defined in
    // llama-graph.cpp; they are library code, not the model's decoder body.
    if (callee_record != nullptr &&
        callee_record->getName() == "llm_graph_context") {
      continue;
    }
    if (declaredInClassHierarchy(owner, callee_record)) {
      // Repeated calls to one helper still describe one remote body.
      remotes.insert(callee->getCanonicalDecl());
    }
  }
  return remotes.size() == 1;
}

class BuilderCallback final : public MatchFinder::MatchCallback {
public:
  void run(const MatchFinder::MatchResult &result) override {
    const auto *constructor =
        result.Nodes.getNodeAs<CXXConstructorDecl>("constructor");
    if (constructor == nullptr || constructor->getBody() == nullptr ||
        result.SourceManager == nullptr || result.Context == nullptr) {
      return;
    }
    if (constructor->getParent()->isLambda()) {
      return;
    }

    ASTContext &context = *result.Context;
    const SourceManager &sm = *result.SourceManager;
    const auto &lang = context.getLangOpts();
    const SourceLocation location =
        sm.getSpellingLoc(constructor->getLocation());
    if (!location.isValid() || !sm.isWrittenInMainFile(location)) {
      return;
    }

    llvm::SmallString<256> canonical_file;
    if (llvm::sys::fs::real_path(sm.getFilename(location), canonical_file)) {
      return;
    }
    std::string file = canonical_file.str().str();
    const std::string models_root = SourceRoot + "/src/models/";
    if (!llvm::StringRef(file).starts_with(models_root)) {
      return;
    }
    // A decoder body inherited from a base class lives in the translation unit
    // that declares it; attribute the analysis to that file so the emitted
    // edits match the bytes they replace.
    const auto file_of = [&](SourceLocation at) -> std::optional<std::string> {
      const SourceLocation spelled = sm.getSpellingLoc(at);
      if (!spelled.isValid() || !sm.isWrittenInMainFile(spelled)) {
        return std::nullopt;
      }
      llvm::SmallString<256> resolved;
      if (llvm::sys::fs::real_path(sm.getFilename(spelled), resolved)) {
        return std::nullopt;
      }
      std::string candidate = resolved.str().str();
      if (!llvm::StringRef(candidate).starts_with(models_root)) {
        return std::nullopt;
      }
      return candidate;
    };
    const std::string qualified = constructor->getQualifiedNameAsString();
    if (qualified.find("::graph") == std::string::npos) {
      return;
    }

    BuilderReport report;
    report.file = llvm::StringRef(file).drop_front(SourceRoot.size() + 1).str();
    report.constructor = constructorIdentity(constructor);
    report.line = sm.getSpellingLineNumber(location);

    const auto *owner_body =
        llvm::dyn_cast<CompoundStmt>(constructor->getBody());

    // A constructor that only prepares the shared helpers of a derived graph
    // builds no graph of its own, so it owns no decoder block to partition.
    // A delegated decoder body is always a statement in this constructor's own
    // body, so an empty body owns no block here whatever a base or delegating
    // initializer sets up; that initializer's own builder is analysed where it
    // is defined. Upstream uses this idiom for helper-only graph variants
    // (glm5-next's `no_build` constructor), so an initializer must not turn an
    // empty body into a decoder candidate with no embedding producer of its
    // own: that fails generation for the whole model family.
    if (owner_body != nullptr && owner_body->body_empty()) {
      report.verdict = "supported_auxiliary";
      report.proof.execution_scope = "final_stage_sidecar";
      report.proof.scope_evidence.emplace_back("helper_construction_only");
      reports_.push_back(std::move(report));
      return;
    }

    // A delegated decoder body is the rewrite target; the constructor only
    // calls it.
    const CompoundStmt *constructor_body =
        delegatedDecoderBody(constructor, owner_body);
    if (constructor_body != nullptr) {
      report.proof.scope_evidence.emplace_back("delegated_decoder_body");
      if (const auto delegated_file = file_of(constructor_body->getBeginLoc())) {
        file = *delegated_file;
        report.file = llvm::StringRef(file).drop_front(SourceRoot.size() + 1).str();
      } else {
        constructor_body = owner_body;
      }
    } else if (delegatesRemoteDecoderBody(constructor, owner_body)) {
      report.verdict = "supported_auxiliary";
      report.proof.execution_scope = "final_stage_sidecar";
      report.proof.scope_evidence.emplace_back("inherited_decoder_body");
      reports_.push_back(std::move(report));
      return;
    } else {
      constructor_body = owner_body;
    }

    FactVisitor facts;
    facts.TraverseStmt(const_cast<CompoundStmt *>(constructor_body));

    // A transformed loop has one terminal end marker plus one marker on each
    // loop-level continue path. More than one end marker is therefore valid,
    // and a whole-model builder with several sequential layer domains carries
    // one begin marker per domain, so any begin marker proves annotation.
    const bool has_begin = !facts.calls["begin_block"].empty();
    const bool has_end = !facts.calls["end_block"].empty();
    if (!facts.has_stage_filter && has_begin && has_end) {
      // A delegated builder instruments its helper bodies alongside the
      // constructor's domains, so constructor markers alone do not prove
      // idempotence: a half-applied transform (constructor pairs without
      // the helper pairs) would pass here and its helper would emit
      // duplicate or missing ordinals at run time.
      if (!delegatedDomainsAnnotated(constructor_body, sm, context)) {
        refuse(report, "partial block-boundary annotation");
        reports_.push_back(std::move(report));
        return;
      }
      report.verdict = "already_transformed";
      reports_.push_back(std::move(report));
      return;
    }
    if (facts.has_stage_filter) {
      refuse(report, "legacy model-local stage filter is not supported");
      reports_.push_back(std::move(report));
      return;
    }
    if (has_begin != has_end) {
      refuse(report, "partial block-boundary annotation");
      reports_.push_back(std::move(report));
      return;
    }

    // MTP/draft heads and encoder sidecars execute in a distinct context
    // attached to the final pipeline stage. They do not consume the primary
    // decoder's [layer_start, layer_end) interval and must never receive the
    // generic stage-loop rewrite. Prove that role from the builder type or
    // its graph inputs/results rather than from an architecture or file name.
    const bool typed_mtp_builder =
        llvm::StringRef(qualified).contains("::graph_mtp::graph_mtp");
    // A cross-context reference alone does not make the whole constructor a
    // sidecar. Some model builders (for example a combined trunk/MTP graph)
    // borrow tensors only in an auxiliary branch while still constructing a
    // normal decoder graph from their own token embedding. Classify the whole
    // constructor as a context sidecar only when it has no primary embedding
    // producer of its own.
    const bool context_sidecar = constructor_body != nullptr &&
                                 containsName(constructor_body, "ctx_other") &&
                                 facts.calls["build_inp_embd"].empty();
    const bool encoder_sidecar =
        facts.calls["build_inp_embd_enc"].size() == 1 &&
        constructor_body != nullptr &&
        containsName(constructor_body, "t_h_nextn");
    if (typed_mtp_builder || context_sidecar || encoder_sidecar) {
      report.verdict = "supported_auxiliary";
      report.proof.execution_scope = "final_stage_sidecar";
      if (typed_mtp_builder) {
        report.proof.scope_evidence.emplace_back("typed_mtp_builder");
      }
      if (context_sidecar) {
        report.proof.scope_evidence.emplace_back("cross_context_input");
      }
      if (encoder_sidecar) {
        report.proof.scope_evidence.emplace_back("encoder_sidecar_output");
      }
      reports_.push_back(std::move(report));
      return;
    }
    const auto &embedding_calls = facts.calls["build_inp_embd"];
    const CallExpr *embedding = nullptr;
    bool standard_embedding = false;
    if (embedding_calls.size() == 1 &&
        embedding_calls.front()->getNumArgs() > 0) {
      embedding = embedding_calls.front();
      standard_embedding = true;
    } else if (embedding_calls.empty()) {
      std::vector<const CallExpr *> token_gathers;
      bool unproven_token_table = false;
      for (const CallExpr *call : facts.calls["ggml_get_rows"]) {
        if (call->getNumArgs() >= 2 &&
            containsName(call->getArg(1), "tok_embd")) {
          unproven_token_table |= tableFromCall(call->getArg(1));
          token_gathers.push_back(call);
        }
      }
      if (!unproven_token_table && token_gathers.size() == 1) {
        embedding = token_gathers.front();
      }
    }
    if (embedding == nullptr) {
      refuse(report, "cannot prove a unique token embedding producer");
      reports_.push_back(std::move(report));
      return;
    }
    const auto activation = assignedName(embedding, context);
    const Stmt *embedding_statement =
        constructor_body == nullptr
            ? nullptr
            : directChildContaining(constructor_body, embedding, sm, lang);
    if (!activation || embedding_statement == nullptr) {
      refuse(report, "cannot prove the embedding activation owner");
      reports_.push_back(std::move(report));
      return;
    }
    report.proof.embedding_owner = true;

    if (facts.layer_loops.empty()) {
      // A constructor may delegate its repeating-layer body to a member
      // helper that each sequential domain invokes with its own slot base.
      // The constructor rewrite cannot target a delegated loop, and every
      // constructor invocation executes all delegated domains, so such a
      // builder is a whole-model graph rather than a partitioned decoder.
      auto delegated = delegatedLayerLoopBounds(constructor_body, sm, lang);
      if (delegated.empty()) {
        refuse(report, "no layer block loop");
        reports_.push_back(std::move(report));
        return;
      }
      report.proof.execution_scope = "multiple_sequential_layer_domains";
      report.proof.scope_evidence = std::move(delegated);
      // A proven per-visit counter structure can carry real block boundaries:
      // every domain iteration snapshots exactly one t_layer_inp slot, so the
      // counter's pre-increment value orders the emitted boundary pairs and
      // the post-snapshot value minus one orders their exits.
      auto visits = delegatedVisitPlan(constructor_body, *activation, context,
                                       sm, lang);
      if (!visits) {
        // The layer domains are proven, but the counter that orders their
        // boundaries is not. Reporting "supported" here shipped builders with
        // no block boundaries at all: the graph filter then cannot partition
        // them, their per-layer state effects never register, and nothing
        // fails. The builder is whole-model only when its domains provably
        // cannot chain; anything else is refused, and the report gate stops
        // the build.
        const auto intervention = delegatedDomainIntervention(
            constructor_body, context, sm, lang,
            delegatedHelperFunctions(constructor_body, sm));
        if (!intervention) {
          std::string domains;
          for (const auto &evidence : report.proof.scope_evidence) {
            if (!domains.empty()) {
              domains += ", ";
            }
            domains += evidence;
          }
          refuse(report, "cannot prove the delegated visit counter for layer "
                         "domains: " + domains);
          reports_.push_back(std::move(report));
          return;
        }
        // Graph work between consecutive domain invocations intervenes on
        // the carried activation, so no block boundary sequence can make
        // each entry the previous exit: the graph stays whole-model.
        report.proof.scope_evidence.emplace_back(*intervention);
        report.verdict = "supported_whole_model";
        reports_.push_back(std::move(report));
        return;
      }
      bool annotations_valid = true;
      for (const delegated_visit_domain &domain : visits->domains) {
        const auto *body = llvm::cast<CompoundStmt>(domain.loop->getBody());
        const std::string counter_name = domain.counter->getNameAsString();
        const std::string snapshot_indent =
            indentationAt(domain.snapshot->getBeginLoc(), sm);
        annotations_valid &= addInsert(
            report.edits, "insert_begin_block", report.file,
            domain.snapshot->getBeginLoc(),
            "begin_block(" + visits->carried + ", " + counter_name + ");\n" +
                snapshot_indent,
            sm);
        const std::string loop_indent = indentationAt(body->getRBracLoc(), sm);
        const std::string end_block_indent =
            llvm::StringRef(snapshot_indent).starts_with(loop_indent)
                ? llvm::StringRef(snapshot_indent)
                      .drop_front(loop_indent.size())
                      .str()
                : snapshot_indent;
        annotations_valid &= addInsert(
            report.edits, "insert_end_block", report.file,
            body->getRBracLoc(),
            end_block_indent + "end_block(" + visits->carried + ", " +
                counter_name + " - 1);\n" + loop_indent,
            sm);
        ExitVisitor exits(context, domain.loop);
        exits.TraverseStmt(const_cast<CompoundStmt *>(body));
        for (const ContinueStmt *statement : exits.continues) {
          const std::string continue_indent =
              indentationAt(statement->getBeginLoc(), sm);
          const auto parents = context.getParents(*statement);
          if (parents.size() == 1 &&
              parents[0].get<CompoundStmt>() != nullptr) {
            annotations_valid &= addInsert(
                report.edits, "insert_end_block_before_continue", report.file,
                statement->getBeginLoc(),
                "end_block(" + visits->carried + ", " + counter_name +
                    " - 1);\n" + continue_indent,
                sm);
            continue;
          }
          const auto next_token =
              clang::Lexer::findNextToken(statement->getEndLoc(), sm, lang);
          if (!next_token || !next_token->is(clang::tok::semi)) {
            annotations_valid = false;
            continue;
          }
          std::string block_indent = continue_indent;
          if (block_indent.empty() && parents.size() == 1) {
            if (const auto *parent = parents[0].get<Stmt>()) {
              block_indent = indentationAt(parent->getBeginLoc(), sm);
            }
          }
          annotations_valid &= addReplace(
              report.edits, "wrap_end_block_before_continue", report.file,
              clang::SourceRange(statement->getBeginLoc(),
                                 next_token->getLocation()),
              "{\n" + block_indent + "    end_block(" + visits->carried + ", " +
                  counter_name + " - 1);\n" + block_indent + "    continue;\n" +
                  block_indent + "}",
              sm, lang);
        }
      }
      if (!annotations_valid || !nonOverlapping(report.edits)) {
        report.edits.clear();
        refuse(report, annotations_valid ? "planned edits overlap"
                                         : "cannot map edit to source bytes");
      } else {
        report.proof.scope_evidence.emplace_back("visit_counter");
        report.proof.scope_evidence.emplace_back("visit_equals_n_layer");
        report.verdict = "transformable";
      }
      reports_.push_back(std::move(report));
      return;
    }
    std::vector<std::pair<int, const ForStmt *>> scored_loops;
    for (const ForStmt *candidate : facts.layer_loops) {
      scored_loops.emplace_back(
          layerLoopScore(candidate, *activation, sm, lang), candidate);
    }
    const int best_score =
        std::max_element(scored_loops.begin(), scored_loops.end(),
                         [](const auto &left, const auto &right) {
                           return left.first < right.first;
                         })
            ->first;
    std::vector<const ForStmt *> best_loops;
    for (const auto &[score, candidate] : scored_loops) {
      if (score == best_score) {
        best_loops.push_back(candidate);
      }
    }
    if (best_score <= 0 || best_loops.size() != 1) {
      if (best_score > 0 && best_loops.size() > 1) {
        std::vector<std::string> domains;
        for (const ForStmt *candidate : best_loops) {
          const auto *candidate_condition =
              llvm::dyn_cast_or_null<BinaryOperator>(candidate->getCond());
          if (candidate_condition == nullptr) {
            domains.clear();
            break;
          }
          domains.push_back(sourceText(
              candidate_condition->getRHS()->getSourceRange(), sm, lang));
        }
        std::sort(domains.begin(), domains.end());
        domains.erase(std::unique(domains.begin(), domains.end()),
                      domains.end());
        if (domains.size() > 1) {
          report.verdict = "supported_whole_model";
          report.proof.execution_scope = "multiple_sequential_layer_domains";
          report.proof.scope_evidence = std::move(domains);
          reports_.push_back(std::move(report));
          return;
        }
      }
      refuse(report, best_loops.size() == 1
                         ? "cannot prove selected layer block loop"
                         : "multiple equally ranked layer block loops");
      reports_.push_back(std::move(report));
      return;
    }
    const ForStmt *loop = best_loops.front();
    const auto *loop_body = llvm::dyn_cast<CompoundStmt>(loop->getBody());
    const auto *init = llvm::cast<clang::DeclStmt>(loop->getInit());
    const auto *loop_var = llvm::cast<VarDecl>(init->getSingleDecl());
    const auto *condition = llvm::cast<BinaryOperator>(loop->getCond());
    report.proof.loop_var = loop_var->getNameAsString();
    report.proof.loop_start =
        sourceText(loop_var->getInit()->getSourceRange(), sm, lang);
    report.proof.loop_end = stableLoopEnd(condition->getRHS(), sm, lang);
    if (loop_body == nullptr || report.proof.loop_start != "0") {
      refuse(report,
             loop_body == nullptr
                 ? "block loop body is not compound"
                 : "block loop start does not match transformation state");
      reports_.push_back(std::move(report));
      return;
    }

    ExitVisitor exits(context, loop);
    exits.TraverseStmt(const_cast<CompoundStmt *>(loop_body));
    report.proof.nonlocal_exits = exits.exits;
    if (!exits.exits.empty()) {
      refuse(report, "block loop contains a non-local exit");
      reports_.push_back(std::move(report));
      return;
    }

    const auto carried =
        layerCarriedName(loop_body, *activation, context, sm, lang);
    if (!carried) {
      refuse(report, "cannot prove the layer-carried activation");
      reports_.push_back(std::move(report));
      return;
    }
    report.proof.activation_in = *carried;
    report.proof.activation_out = *carried;

    const auto hyperconnection =
        hyperconnectionPrelude(constructor_body, loop, embedding_statement,
                               *activation, *carried, sm, lang);
    const auto altup =
        altupPrelude(constructor_body, loop, *activation, *carried, sm, lang);
    const auto per_layer_projection = perLayerTokenProjection(
        constructor_body, loop, *activation, facts, context, sm, lang);
    if (per_layer_projection && !altup &&
        per_layer_projection->owner == nullptr) {
      refuse(report, "per-layer projection is not owned by a guarded block");
      reports_.push_back(std::move(report));
      return;
    }
    const auto attention_positions =
        rangeAwareInput(constructor_body, loop, loop_body, facts,
                        "build_inp_pos", "is_recr", context, sm, lang);
    const auto attention_scale = rangeAwareInput(
        constructor_body, loop, loop_body, facts, "build_inp_attn_scale",
        "n_no_rope_layer_step", context, sm, lang);
    const auto ple_input =
        rangeAwareInput(constructor_body, loop, loop_body, facts,
                        "build_inp_ple", "is_ple", context, sm, lang);
    const auto rwkv_first =
        rwkvFirstValue(constructor_body, loop_body, facts, sm, lang);
    const bool kimi_k3_residual_sideband =
        llvm::StringRef(report.file).ends_with("src/models/kimi-k3.cpp") &&
        containsName(constructor_body, "res_bs") &&
        containsName(constructor_body, "use_attn_res");
    const bool glm_dsa_top_k_sideband =
        facts.calls.count("build_attn_inp_k_dsa") != 0 &&
        containsName(constructor_body, "prev_top_k") &&
        containsName(constructor_body, "is_indexer_full");
    const auto stage_zero_sidebands =
        stageZeroSidebands(loop_body, report.proof.loop_var);
    const auto stage_zero_embedding_checks = stageZeroEmbeddingModeChecks(
        constructor_body, embedding_statement, loop, *carried, sm, lang);
    if (*activation != *carried && !hyperconnection) {
      refuse(report,
             "layer-carried activation differs from the embedding without a "
             "proven hyperconnection prelude");
      reports_.push_back(std::move(report));
      return;
    }
    if (hyperconnection) {
      report.proof.scope_evidence.emplace_back(
          "hyperconnection_activation_frontier");
    }
    if (altup) {
      report.proof.scope_evidence.emplace_back("altup_activation_frontier");
    }
    if (per_layer_projection) {
      report.proof.scope_evidence.emplace_back(
          "per_layer_token_projection_sideband");
    }
    if (attention_positions) {
      report.proof.scope_evidence.emplace_back(
          "range_owned_attention_positions");
    }
    if (attention_scale) {
      report.proof.scope_evidence.emplace_back("range_owned_attention_scale");
    }
    if (ple_input) {
      report.proof.scope_evidence.emplace_back("range_owned_ple_input");
    }
    if (rwkv_first) {
      report.proof.scope_evidence.emplace_back("rwkv_first_value_sideband");
    }
    if (kimi_k3_residual_sideband) {
      report.proof.scope_evidence.emplace_back("kimi_k3_residual_sideband");
    }
    if (glm_dsa_top_k_sideband) {
      report.proof.scope_evidence.emplace_back("glm_dsa_top_k_sideband");
    }
    if (!stage_zero_sidebands.empty()) {
      report.proof.scope_evidence.emplace_back("stage_zero_loop_sideband");
    }
    if (!stage_zero_embedding_checks.empty()) {
      report.proof.scope_evidence.emplace_back(
          "stage_zero_embedding_mode_check");
    }

    std::vector<const BinaryOperator *> preloop_activation_assignments;
    if (!hyperconnection && *activation == *carried) {
      const auto embedding_end =
          tokenRange(embedding_statement->getSourceRange(), sm, lang);
      const auto loop_begin = fileOffset(loop->getBeginLoc(), sm);
      if (!embedding_end || !loop_begin) {
        refuse(report, "cannot locate the pre-loop activation region");
        reports_.push_back(std::move(report));
        return;
      }
      const uint64_t prelude_begin =
          embedding_end->first + embedding_end->second;
      for (const BinaryOperator *assignment :
           assignmentsTo(constructor_body, *carried)) {
        const auto offset = fileOffset(assignment->getBeginLoc(), sm);
        if (offset && *offset >= prelude_begin && *offset < *loop_begin) {
          const Stmt *statement =
              directChildContaining(constructor_body, assignment, sm, lang);
          if (altup && statement == altup->statement) {
            continue;
          }
          if (const auto *conditional =
                  llvm::dyn_cast_or_null<IfStmt>(statement);
              conditional != nullptr && conditional->getElse() != nullptr) {
            refuse(report,
                   "pre-loop activation conditional has an else branch");
            reports_.push_back(std::move(report));
            return;
          }
          preloop_activation_assignments.push_back(assignment);
        }
      }
      if (!preloop_activation_assignments.empty()) {
        report.proof.scope_evidence.emplace_back("guarded_embedding_prelude");
      }
    }

    const auto &output_calls = facts.calls["build_inp_out_ids"];
    const CallExpr *output_call = nullptr;
    if (output_calls.size() == 1) {
      output_call = output_calls.front();
    } else if (output_calls.size() > 1) {
      const auto loop_end_offset = fileOffset(loop->getEndLoc(), sm);
      std::vector<const CallExpr *> postloop_output_calls;
      for (const CallExpr *candidate : output_calls) {
        const auto candidate_offset = fileOffset(candidate->getBeginLoc(), sm);
        if (loop_end_offset && candidate_offset &&
            *candidate_offset > *loop_end_offset) {
          postloop_output_calls.push_back(candidate);
        }
      }
      if (postloop_output_calls.size() != 1) {
        refuse(report, "multiple primary build_inp_out_ids calls");
        reports_.push_back(std::move(report));
        return;
      }
      output_call = postloop_output_calls.front();
      report.proof.scope_evidence.emplace_back("sidecar_output_excluded");
    }
    report.proof.output_owner = output_call != nullptr;

    // Graph Filter V2 keeps model builders stage-independent. Generated
    // family edits only declare semantic block boundaries; the generic
    // planner/realizer owns all slicing, frontier, and residency decisions.
    {
      bool annotations_valid = true;
      const std::string inner_indent =
          indentationAt((*loop_body->body_begin())->getBeginLoc(), sm);
      const auto body_begin = clang::Lexer::getLocForEndOfToken(
          loop_body->getLBracLoc(), 0, sm, lang);
      annotations_valid &= addInsert(
          report.edits, "insert_begin_block", report.file, body_begin,
          "\n" + inner_indent + "begin_block(" + *carried + ", " +
              report.proof.loop_var + ");\n",
          sm);

      const std::string loop_indent =
          indentationAt(loop_body->getRBracLoc(), sm);
      const std::string end_block_indent =
          llvm::StringRef(inner_indent).starts_with(loop_indent)
              ? llvm::StringRef(inner_indent)
                    .drop_front(loop_indent.size())
                    .str()
              : inner_indent;
      annotations_valid &= addInsert(
          report.edits, "insert_end_block", report.file,
          loop_body->getRBracLoc(),
          end_block_indent + "end_block(" + *carried + ", " +
              report.proof.loop_var + ");\n" + loop_indent,
          sm);
      for (const clang::ContinueStmt *statement : exits.continues) {
        const std::string continue_indent =
            indentationAt(statement->getBeginLoc(), sm);
        const auto parents = context.getParents(*statement);
        if (parents.size() == 1 &&
            parents[0].get<CompoundStmt>() != nullptr) {
          annotations_valid &= addInsert(
              report.edits, "insert_end_block_before_continue", report.file,
              statement->getBeginLoc(),
              "end_block(" + *carried + ", " + report.proof.loop_var +
                  ");\n" + continue_indent,
              sm);
          continue;
        }
        const auto next_token =
            clang::Lexer::findNextToken(statement->getEndLoc(), sm, lang);
        if (!next_token || !next_token->is(clang::tok::semi)) {
          annotations_valid = false;
          continue;
        }
        std::string block_indent = continue_indent;
        if (block_indent.empty() && parents.size() == 1) {
          if (const auto *parent = parents[0].get<Stmt>()) {
            block_indent = indentationAt(parent->getBeginLoc(), sm);
          }
        }
        annotations_valid &= addReplace(
            report.edits, "wrap_end_block_before_continue", report.file,
            clang::SourceRange(statement->getBeginLoc(),
                               next_token->getLocation()),
            "{\n" + block_indent + "    end_block(" + *carried + ", " +
                report.proof.loop_var + ");\n" + block_indent +
                "    continue;\n" + block_indent + "}",
            sm, lang);
      }
      if (!annotations_valid || !nonOverlapping(report.edits)) {
        report.edits.clear();
        refuse(report, annotations_valid ? "planned edits overlap"
                                         : "cannot map edit to source bytes");
      } else {
        report.verdict = "transformable";
      }
      reports_.push_back(std::move(report));
      return;
    }

  }

  int finish() {
    std::sort(reports_.begin(), reports_.end(),
              [](const auto &left, const auto &right) {
                return std::tie(left.file, left.line, left.constructor) <
                       std::tie(right.file, right.line, right.constructor);
              });

    int apply_result = 0;
    if (Apply) {
      apply_result = applyEdits();
    }
    const int report_result = writeReport();
    return apply_result != 0 ? apply_result : report_result;
  }

private:
  static void refuse(BuilderReport &report, llvm::StringRef reason) {
    report.verdict = "unsupported_shape";
    report.unsupported_reason = reason.str();
    report.edits.clear();
  }

  int applyEdits() {
    std::map<std::string, std::vector<Edit>> by_file;
    for (const auto &report : reports_) {
      if (report.verdict != "transformable") {
        continue;
      }
      for (const auto &edit : report.edits) {
        by_file[edit.file].push_back(edit);
      }
    }
    for (auto &[file, edits] : by_file) {
      const std::string source_file = SourceRoot + "/" + file;
      std::ifstream input(source_file, std::ios::binary);
      if (!input) {
        llvm::errs() << "cannot read " << source_file << "\n";
        return 1;
      }
      std::string contents((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
      std::sort(edits.begin(), edits.end(),
                [](const Edit &left, const Edit &right) {
                  // The text is part of the ordering key so that identical
                  // replacements are always adjacent: std::sort is not stable
                  // and std::unique only removes adjacent duplicates.
                  return std::tie(left.offset, left.length, left.text) >
                         std::tie(right.offset, right.length, right.text);
                });
      // A decoder body inherited from a base class is reached from every
      // builder that calls it, so identical replacements arrive more than once.
      edits.erase(std::unique(edits.begin(), edits.end(),
                              [](const Edit &left, const Edit &right) {
                                return std::tie(left.offset, left.length,
                                                left.text) ==
                                       std::tie(right.offset, right.length,
                                                right.text);
                              }),
                  edits.end());
      for (const auto &edit : edits) {
        if (edit.offset + edit.length > contents.size()) {
          llvm::errs() << "edit outside file " << source_file << "\n";
          return 1;
        }
        contents.replace(edit.offset, edit.length, edit.text);
      }
      std::error_code error;
      llvm::raw_fd_ostream output(source_file, error, llvm::sys::fs::OF_None);
      if (error) {
        llvm::errs() << "cannot write " << source_file << ": "
                     << error.message() << "\n";
        return 1;
      }
      output << contents;
    }
    return 0;
  }

  int writeReport() const {
    llvm::json::Array builders;
    int64_t transformable = 0;
    int64_t already_transformed = 0;
    int64_t unsupported_shape = 0;
    int64_t supported_auxiliary = 0;
    int64_t supported_whole_model = 0;
    int64_t errors = 0;
    for (const auto &report : reports_) {
      if (report.verdict == "transformable") {
        ++transformable;
      } else if (report.verdict == "already_transformed") {
        ++already_transformed;
      } else if (report.verdict == "unsupported_shape") {
        ++unsupported_shape;
      } else if (report.verdict == "supported_auxiliary") {
        ++supported_auxiliary;
      } else if (report.verdict == "supported_whole_model") {
        ++supported_whole_model;
      } else {
        ++errors;
      }

      llvm::json::Array edits;
      for (const auto &edit : report.edits) {
        edits.push_back(llvm::json::Object{
            {"file", edit.file},
            {"kind", edit.kind},
            {"range", llvm::json::Array{static_cast<int64_t>(edit.offset),
                                        static_cast<int64_t>(edit.offset +
                                                             edit.length)}},
            {"text", edit.text},
        });
      }
      llvm::json::Array exits;
      for (const auto &exit : report.proof.nonlocal_exits) {
        exits.push_back(exit);
      }
      llvm::json::Object proof{
          {"activation_in", report.proof.activation_in},
          {"activation_out", report.proof.activation_out},
          {"embedding_owner", report.proof.embedding_owner},
          {"loop", llvm::json::Object{{"end", report.proof.loop_end},
                                      {"start", report.proof.loop_start},
                                      {"var", report.proof.loop_var}}},
          {"nonlocal_exits", std::move(exits)},
          {"execution_scope", report.proof.execution_scope},
          {"scope_evidence",
           [&report]() {
             llvm::json::Array evidence;
             for (const auto &item : report.proof.scope_evidence) {
               evidence.push_back(item);
             }
             return evidence;
           }()},
          {"output_owner", report.proof.output_owner},
          {"terminal_predicates", llvm::json::Array{}},
      };
      builders.push_back(llvm::json::Object{
          {"constructor", report.constructor},
          {"edits", std::move(edits)},
          {"file", report.file},
          {"line", static_cast<int64_t>(report.line)},
          {"proof", std::move(proof)},
          {"unsupported_reason",
           report.unsupported_reason.empty()
               ? llvm::json::Value(nullptr)
               : llvm::json::Value(report.unsupported_reason)},
          {"verdict", report.verdict},
      });
    }

    std::error_code error;
    llvm::raw_fd_ostream output(ReportPath, error);
    if (error) {
      llvm::errs() << "cannot write report " << ReportPath << ": "
                   << error.message() << "\n";
      return 1;
    }
    output << llvm::formatv(
        "{0:2}\n", llvm::json::Value(llvm::json::Object{
                       {"builders", std::move(builders)},
                       {"generator_version", "0.5.0"},
                       {"llama_cpp_commit", LlamaCommit},
                       {"schema_version", 1},
                       {"source_root", SourceRoot},
                       {"summary",
                        llvm::json::Object{
                            {"already_transformed", already_transformed},
                            {"error", errors},
                            {"supported_auxiliary", supported_auxiliary},
                            {"supported_whole_model", supported_whole_model},
                            {"transformable", transformable},
                            {"unsupported_shape", unsupported_shape}}},
                   }));
    return 0;
  }

  std::vector<BuilderReport> reports_;
};

} // namespace

int main(int argc, const char **argv) {
  auto parser = clang::tooling::CommonOptionsParser::create(
      argc, argv, RewriterCategory, llvm::cl::OneOrMore);
  if (!parser) {
    llvm::errs() << llvm::toString(parser.takeError());
    return 1;
  }

  llvm::SmallString<256> canonical_source_root;
  if (const std::error_code error =
          llvm::sys::fs::real_path(SourceRoot, canonical_source_root)) {
    llvm::errs() << "cannot resolve source root " << SourceRoot << ": "
                 << error.message() << "\n";
    return 1;
  }
  SourceRoot = canonical_source_root.str().str();

  clang::tooling::ClangTool tool(parser->getCompilations(),
                                 parser->getSourcePathList());
  BuilderCallback callback;
  MatchFinder finder;
  finder.addMatcher(
      cxxConstructorDecl(isDefinition(), isExpansionInMainFile(),
                         unless(clang::ast_matchers::isTemplateInstantiation()))
          .bind("constructor"),
      &callback);

  const int run_result =
      tool.run(clang::tooling::newFrontendActionFactory(&finder).get());
  if (run_result != 0) {
    return run_result;
  }
  return callback.finish();
}
